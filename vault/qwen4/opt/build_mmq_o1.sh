#!/usr/bin/env bash
# variant of the CUDA backend library with mmq.cu assembled by ptxas at -O1 (catalog rule: test the ptxas level before
# blaming the logic): compiles only mmq.cu out of tree and links it with the other objects of the current build
Q=$MODELS_DIR/qwen4; S=$Q/llama-p2p; W=$S/build/ggml/src/ggml-cuda; OUT=$S/build_o1; DST=$Q/bin_wip_t21_o1
cd $W || exit 1
DEF=$(grep "^CUDA_DEFINES = " CMakeFiles/ggml-cuda.dir/flags.make | sed 's/^CUDA_DEFINES = //')
FLG=$(grep "^CUDA_FLAGS = " CMakeFiles/ggml-cuda.dir/flags.make | sed 's/^CUDA_FLAGS = //')
eval "nice -n 5 /usr/local/cuda-13.5/bin/nvcc -forward-unknown-to-host-compiler $DEF --options-file CMakeFiles/ggml-cuda.dir/includes_CUDA.rsp $FLG -Xptxas -O1 -x cu -c $S/ggml/src/ggml-cuda/mmq.cu -o $OUT/mmq.cu.o" || { echo "O1 COMPILE FAILED"; exit 1; }
sed "s#CMakeFiles/ggml-cuda.dir/mmq.cu.o#$OUT/mmq.cu.o#" CMakeFiles/ggml-cuda.dir/objects1.rsp > $OUT/objects1.rsp
grep -c "$OUT/mmq.cu.o" $OUT/objects1.rsp
/usr/bin/g++ -fPIC -shared -Wl,-soname,libggml-cuda.so.1 -o $OUT/libggml-cuda.so.1.2.0 @$OUT/objects1.rsp @CMakeFiles/ggml-cuda.dir/linkLibs.rsp -L"/usr/local/cuda-13.5/targets/x86_64-linux/lib/stubs" -L"/usr/local/cuda-13.5/targets/x86_64-linux/lib" || { echo "O1 LINK FAILED"; exit 1; }
[ -e $DST ] || cp -a $Q/bin_wip_t21 $DST
cp $OUT/libggml-cuda.so.1.2.0 $DST/libggml-cuda.so.1.2.0
ls -la $DST/libggml-cuda.so.1.2.0 $Q/bin_wip_t21/libggml-cuda.so.1.2.0
echo "O1 BUILD DONE"
