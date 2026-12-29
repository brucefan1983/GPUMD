# NNAP potential

This example performs a one-step GPUMD calculation for Cu using the NNAP model in `../../potentials/nnap/Cu.json`.

This example requires an NNAP-enabled GPUMD build (`USE_NNAP` with Make or
`PKG_NNAP` with CMake) together with the required jse/JNI environment. See the
[installation guide](../../doc/installation.rst) for the build instructions.

Run:

```bash
/path/to/gpumd
```

The optional script compares the energy, forces, and stress in the last frame of `dump.xyz` with the Java/JSE NNAP results.

```bash
jse diffxyz.groovy
```
