Command-line tools for running and converting **LittleBit** models. Unpack and run; there is nothing else to install. They do not run ordinary GGUF models, and no model is included.

| System | Download ends in | Runs on |
| --- | --- | --- |
| Mac (Apple Silicon, macOS 13+) | `macos-arm64.tar.gz` | GPU (Metal) or CPU |
| Windows 10/11, Intel or AMD | `windows-x86_64.zip` | CPU; Vulkan is experimental |
| Windows on ARM | `windows-arm64.zip` | CPU; Vulkan is experimental |
| Linux, Intel or AMD (glibc 2.35+) | `linux-x86_64.tar.gz` | CPU; Vulkan is experimental |
| Linux on ARM (glibc 2.35+) | `linux-arm64.tar.gz` | CPU; Vulkan is experimental |

Intel and AMD processors need AVX2 and FMA (most since 2013).

**Known limits**
- The Vulkan backend (`--backend vulkan`) has been checked for correct results on a software driver, but not tried or timed on a real Windows or Linux GPU.
- The Mac tools are not notarized. If macOS blocks them after a browser download, run `xattr -d com.apple.quarantine rokaiko-lb-run rokaiko-lb-convert` in the unpacked folder.

`SHA256SUMS.txt` lists the checksum of each download.
