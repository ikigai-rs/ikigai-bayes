#!/bin/sh
# Regenerate tests/fixtures/upgrade/<tag>/ from every release tag: the state directory that
# release writes (plaintext up to 0.4, sealed X25519 to tests/fixtures/upgrade/x25519.key from
# 0.5) and the answers it gave (answers.txt). Each tag is exported with `git archive` (not
# checked out) to a temporary directory and runs scripts/upgrade-fixtures/generate.rs there
# with its own code. Run from the repository root:
#
#     scripts/make-upgrade-fixtures.sh            # every tag v*
#     scripts/make-upgrade-fixtures.sh v0.6.0     # one
set -eu
root=$(pwd)
tags=${*:-$(git tag --list 'v*' --sort=version:refname)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for tag in $tags; do
    src="$work/$tag"
    mkdir -p "$src"
    git archive "$tag" | tar -x -C "$src"
    cp scripts/upgrade-fixtures/generate.rs "$src/tests/zz_upgrade_fixture.rs"
    out="$root/tests/fixtures/upgrade/$tag"
    rm -rf "$out"
    mkdir -p "$out"
    flags=""
    if [ -f "$src/src/at_rest.rs" ]; then flags="--cfg sealed"; fi
    (cd "$src" && RUSTFLAGS="$flags --check-cfg=cfg(sealed)" FIXTURE_OUT="$out" \
        FIXTURE_KEY="$root/tests/fixtures/upgrade/x25519.key" \
        CARGO_TARGET_DIR="$work/target-$tag" \
        cargo test --quiet --test zz_upgrade_fixture)
    rm -f "$out/state/LOCK"
    echo "$tag: $(ls "$out/state" | tr '\n' ' ')"
done
