# Linear-Time Transport with Rectified Flows 

This is the demo code of the paper [Linear-Time Transport with Rectified Flows](https://perso.liris.cnrs.fr/david.coeurjolly/publication/rectflow-25/rectflow-25.pdf), Khoa Do, David Coeurjolly, Pooran Memari, Nicolas Bonneel, ACM Transactions on Graphics (Proceedings of SIGGRAPH) August 2025.

**Abstract**: Matching probability distributions allows to compare or interpolate them, or model their manifold. Optimal transport is a tool that solves this matching problem. However, despite the development of numerous exact and approximate algorithms, these approaches remain too slow for large datasets due to the inherent challenge of optimizing transport plans. Taking intuitions from recent advances in rectified flows we propose an algorithm that, while not resulting in optimal transport plans, produces transport plans from uniform densities to densities stored on grids that resemble the optimal ones in practice. Our algorithm has linear-time complexity with respect to the problem size and is embarrassingly parallel. It is also trivial to implement, essentially computing three summed-area tables and advecting particles with velocities easily computed from these tables using simple arithmetic. This already allows for applications such as stippling and area-preserving mesh parameterization. Combined with linearized transport ideas, we further extend our approach to match two non-uniform distributions. This allows for wider applications such as shape interpolation or barycenters, matching the quality of more complex optimal or approximate transport solvers while resulting in orders of magnitude speedups. We illustrate our applications in 2D and 3D.


## Stippling from an image

In this folder: 

```
c++ -O3 -o main main.cpp flow.cpp -I.
```

Running this example should produce an `outAdvectedBNOT.svg` file with the stippling of the image `lionOrigami.bmp`.

Alternatively, CUDA code is available to run on the GPU:

```
nvcc -O3 -o stippling_cuda stippling_cuda.cu
```

Running this code should similarly produce `output.svg'.

## Interactive stippling

These demos require the opencv library.

```
cd opencv-demo
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make
```

Then, the  `brush` executable samples a density you can adjust with the mouse (left and right clicks). Upsampling can be achieved by the "u" key.

The `webcam` uses the default webcam (if present) and samples it as a density.


## Interpolation

Interpolation CUDA demo (not much faster than analogous CPU version):

```
nvcc -O3 -o interp_cuda interp_cuda.cu
```

Running this code should similarly produce `out_interp.png`, interpolating from `caterpillar.png` to `butterfly_simple.png` with 5 interpolation steps.
