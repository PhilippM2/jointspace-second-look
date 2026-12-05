Second Look - offline install bundle (Ubuntu 24.04, x86_64)

Contents
  python/                    relocatable CPython 3.12 (python-build-standalone)
  wheels/                    every Python package needed, as wheels
  requirements-*.txt         exact pinned versions for the runtime and robot environments
  second-look-src.tar.gz     the code (git commit in SOURCE_COMMIT)
  install.sh                 the installer
  SHA256SUMS                 checked by install.sh before anything is installed

Install (no internet needed, no sudo, nothing outside TARGET_DIR is changed):
  bash install.sh [TARGET_DIR]          default TARGET_DIR: ~/second-look

Rebuild the bundle (needs internet): bash scripts/build_offline_bundle.sh   (in the repo)
