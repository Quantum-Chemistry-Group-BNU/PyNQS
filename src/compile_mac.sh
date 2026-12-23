#!/bin/bash

rm *.so
rm -fr build

echo "=== 设置 ARM64 编译环境 ==="

# 获取 PyTorch 库路径
TORCH_LIB=$(python -c "import torch; import os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
TORCH_INCLUDE=$(python -c "import torch; import os; print(os.path.join(os.path.dirname(torch.__file__), 'include'))")

echo "Torch lib: $TORCH_LIB"
echo "Torch include: $TORCH_INCLUDE"

# 设置环境变量
export MACOSX_DEPLOYMENT_TARGET=11.0
export ARCHFLAGS="-arch arm64"
export CFLAGS="-arch arm64 -O2 -stdlib=libc++"
export CXXFLAGS="-arch arm64 -O2 -stdlib=libc++"
export LDFLAGS="-arch arm64 -stdlib=libc++ -L$TORCH_LIB -Wl,-rpath,$TORCH_LIB"

# 设置编译器
export CC="clang -arch arm64"
export CXX="clang++ -arch arm64 -std=c++17"

echo "环境变量设置:"
echo "ARCHFLAGS: $ARCHFLAGS"
echo "CXX: $CXX"

echo "=== 重新编译所有扩展 ==="

# 方法1: 使用 setup.py 编译
python setup.py build_ext --inplace --force

# 方法2: 或者使用 pip
# pip install -e .

echo "=== 验证生成的 .so 文件架构 ==="

for sofile in pynqs/libs/*.so; do
    if [ -f "$sofile" ]; then
        echo "检查: $(basename $sofile)"
        file "$sofile"
    fi
done

mv *.so ../pynqs/libs/
