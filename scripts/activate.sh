#!/usr/bin/env bash
# Defaults apply on build/login nodes too; caller overrides take precedence.
export FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-90}"
export MAX_JOBS="${MAX_JOBS:-8}"
