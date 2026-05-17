# zigllm

Clean export of the runnable `zigllm` project from the larger research repo.

This export keeps the code paths that are actually useful for a public repo:
- chat / generate / OpenAI-compatible HTTP serve
- embedding CLI
- embedding + RAG server path
- minimal docs
- minimal client SDKs
- required native shims

It does **not** include git metadata, session journals, research notes, or the parent repo's large top-level document archive.

## Included

- `src/` — Zig runtime source
- `shims/` — native Objective-C/C++ shims used by the build
- `mfa_extract/mfa.h` and `mfa_extract/ccv_nnc_shim.h` — header surface needed by the build
- `docs/` — concise user-facing docs
- `clients/` — minimal Python / TypeScript / bash clients
- `README.upstream.md` and `build.upstream.zig` — original files copied from the source project for reference

## Not included

- `.git/`
- root research notes from the parent repo
- session journals / planning docs
- parent repo memory files
- model weights
- vendor libraries / build artifacts

## Expected external assets

This project still expects external dependencies and model assets to exist relative to the repo layout used by the original project:
- `vendor/llama-cpp-latest/...`
- `vendor/mlx-c/...`
- `vendor/minja/include/...`
- optionally local MFA artifacts under `mfa_extract/` when building with MFA enabled
- `models/...`

So this folder is a **clean code export**, not yet a fully self-contained standalone distribution.

## Recommended next step before GitHub

If you want this to be a truly standalone public repo, the next cleanup should be:
1. rewrite `build.zig` to target only the default ggml path plus embedding
2. remove MLX/algebra/IREE-only link baggage from the default build
3. make `vendor/` and `models/` expectations explicit in the top-level README
4. optionally vendor or submodule the required third-party trees

## Upload

Upload the contents of this folder as a new GitHub repo root:

`/Users/wangtz/projects/claude/research/iree/.claude/worktrees/zigllm-export-clean/zigllm-export`
