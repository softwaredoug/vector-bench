#!/usr/bin/env bash

set -euo pipefail

PYLUCENE_VERSION="${PYLUCENE_VERSION:-10.0.0}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12.13}"
PYLUCENE_ROOT="${PYLUCENE_ROOT:-$PWD/.pylucene}"
VENV="${VENV:-$PWD/.venv}"
ARCHIVE="pylucene-${PYLUCENE_VERSION}-src.tar.gz"
BASE_URL="https://downloads.apache.org/lucene/pylucene"

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

command -v asdf >/dev/null || die "asdf is required"
command -v uv >/dev/null || die "uv is required"
command -v make >/dev/null || die "GNU make is required"
command -v curl >/dev/null || die "curl is required"

asdf install
JAVA_HOME="$(asdf where java)"
export JAVA_HOME

[[ -x "$JAVA_HOME/bin/java" ]] || die "asdf Java installation is missing $JAVA_HOME/bin/java"
[[ -x "$JAVA_HOME/bin/javac" ]] || die "a JDK is required; javac was not found"
JAVA_MAJOR="$("$JAVA_HOME/bin/java" -version 2>&1 | awk -F '[.\"]' '/version/ { print ($2 == "1" ? $3 : $2); exit }')"
(( JAVA_MAJOR >= 21 )) || die "PyLucene 10 requires Java 21 or newer; found Java $JAVA_MAJOR"

mkdir -p "$PYLUCENE_ROOT"
uv venv --python "$PYTHON_VERSION" "$VENV"
# JCC 3.15 uses pkg_resources while detecting shared-library support.
uv pip install --python "$VENV/bin/python" pip 'setuptools<82' build wheel

archive_path="$PYLUCENE_ROOT/$ARCHIVE"
checksum_path="$archive_path.sha256"
if [[ ! -f "$archive_path" ]]; then
    curl --fail --location --show-error --retry 3 --output "$archive_path" "$BASE_URL/$ARCHIVE"
fi
curl --fail --location --show-error --retry 3 --output "$checksum_path" "$BASE_URL/$ARCHIVE.sha256"
(cd "$PYLUCENE_ROOT" && shasum -a 256 -c "$ARCHIVE.sha256")

source_dir="$PYLUCENE_ROOT/pylucene-${PYLUCENE_VERSION}"
if [[ ! -d "$source_dir" ]]; then
    tar -xzf "$archive_path" -C "$PYLUCENE_ROOT"
fi

case "$(uname -m)" in
    arm64|aarch64) jcc_arch=arm64 ;;
    x86_64|amd64) jcc_arch=x86_64 ;;
    *) die "unsupported CPU architecture: $(uname -m)" ;;
esac

export PATH="$VENV/bin:$PATH"
export PYTHON="$VENV/bin/python"
export PREFIX_PYTHON="$VENV"
export JCC="$PYTHON -m jcc --shared --arch $jcc_arch"

(cd "$source_dir/jcc" && JCC_JDK="$JAVA_HOME" "$PYTHON" setup.py build install)

make -C "$source_dir" \
    PYTHON="$PYTHON" \
    PREFIX_PYTHON="$PREFIX_PYTHON" \
    JCC="$JCC" \
    NUM_FILES="${NUM_FILES:-16}" \
    MODERN_PACKAGING=true \
    all
make -C "$source_dir" \
    PYTHON="$PYTHON" \
    PREFIX_PYTHON="$PREFIX_PYTHON" \
    JCC="$JCC" \
    NUM_FILES="${NUM_FILES:-16}" \
    MODERN_PACKAGING=true \
    test

printf 'PyLucene %s installed in %s\n' "$PYLUCENE_VERSION" "$VENV"
