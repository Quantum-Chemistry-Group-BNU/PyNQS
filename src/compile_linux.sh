#!/bin/bash

rm *.so
rm -fr build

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
