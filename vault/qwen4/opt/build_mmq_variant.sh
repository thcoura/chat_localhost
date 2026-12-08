#!/usr/bin/env bash
# variant of the CUDA backend library that differs only in the Q8_0 instance of the MMQ kernels
# (template-instances/mmq-instance-q8_0.cu, where mul_mat_q<Q8_0,...> is compiled; mmq.cu only holds the host code):
# compiles that file out of tree with extra nvcc flags and links it with the other objects of the current build. Usage: opt/build_mmq_variant.sh <name> <extra nvcc flags...>
#   opt/build_mmq_variant.sh o1 -Xptxas -O1          ptxas at -O1 (catalog rule: test the ptxas level before the logic)
#   opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1   Q8_0 row address without the embedded constant
Q=$MODELS_DIR/qwen4; S=$Q/llama-p2p; W=$S/build/ggml/src/ggml-cuda; N=$1; shift; BASE=${BASE:-$Q/bin_wip_t21}; OUT=$S/build_$N; DST=${BASE}_$N
mkdir -p $OUT; rm -f $OUT/*.o $OUT/objects1.rsp; cd $W || exit 1
DEF=$(grep "^CUDA_DEFINES = " CMakeFiles/ggml-cuda.dir/flags.make | sed 's/^CUDA_DEFINES = //')
FLG=$(grep "^CUDA_FLAGS = " CMakeFiles/ggml-cuda.dir/flags.make | sed 's/^CUDA_FLAGS = //')
eval "nice -n 5 /usr/local/cuda-13.5/bin/nvcc -forward-unknown-to-host-compiler $DEF --options-file CMakeFiles/ggml-cuda.dir/includes_CUDA.rsp $FLG $* -x cu -c $S/ggml/src/ggml-cuda/template-instances/mmq-instance-q8_0.cu -o $OUT/mmq-instance-q8_0.cu.o" || { echo "VARIANT $N COMPILE FAILED"; exit 1; }
sed "s#CMakeFiles/ggml-cuda.dir/template-instances/mmq-instance-q8_0.cu.o#$OUT/mmq-instance-q8_0.cu.o#" CMakeFiles/ggml-cuda.dir/objects1.rsp > $OUT/objects1.rsp
grep -q "$OUT/mmq-instance-q8_0.cu.o" $OUT/objects1.rsp || { echo "VARIANT $N OBJECT NOT REPLACED"; exit 1; }
/usr/bin/g++ -fPIC -shared -Wl,-soname,libggml-cuda.so.1 -o $OUT/libggml-cuda.so.1.2.0 @$OUT/objects1.rsp @CMakeFiles/ggml-cuda.dir/linkLibs.rsp -L"/usr/local/cuda-13.5/targets/x86_64-linux/lib/stubs" -L"/usr/local/cuda-13.5/targets/x86_64-linux/lib" || { echo "VARIANT $N LINK FAILED"; exit 1; }
[ -e $DST ] || cp -a $BASE $DST
cp $OUT/libggml-cuda.so.1.2.0 $DST/libggml-cuda.so.1.2.0
echo "VARIANT $N BUILD DONE"
