Rokaiko LB Engine
https://github.com/KaliforniaGator/rokaiko-lb-engine

Two command-line tools. They need nothing else installed.

  rokaiko-lb-run       runs a LittleBit model
  rokaiko-lb-convert   turns a Hugging Face LittleBit checkpoint into a GGUF

They run LittleBit models only. Ordinary GGUF files (Llama, Qwen and so on)
need llama.cpp. No model is included, and models have their own licenses.

  ./rokaiko-lb-run --model model.gguf --chat "Write a haiku." --greedy 64
  ./rokaiko-lb-run --help

Requirements
  macOS    13 or later, Apple Silicon. Uses the GPU through Metal.
  Linux    glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36).
  Windows  10 or 11.
  On x86-64, the processor needs AVX2 and FMA (most since 2013).

Linux and Windows use the CPU unless you add --backend vulkan. The Vulkan
backend is experimental: its results are checked on a software driver, but
it has not been tried or timed on a real Windows or Linux GPU.

macOS: the tools are not notarized by Apple. If macOS blocks them after a
browser download, run this in the unpacked folder:

  xattr -d com.apple.quarantine rokaiko-lb-run rokaiko-lb-convert

Licensed under Apache 2.0 (LICENSE, NOTICE). Code from other projects is
listed in THIRD-PARTY-NOTICES.txt.
