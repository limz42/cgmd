#!/bin/bash
# 安装 Flash Attention 2

echo "=========================================="
echo "安装 Flash Attention 2"
echo "=========================================="

echo ""
echo "【方法1】使用 pip 安装预编译版本（推荐，速度快）"
echo "pip install flash-attn"
echo ""

echo "【方法2】从源码编译（如果方法1失败）"
echo "pip install flash-attn --no-build-isolation"
echo ""

echo "【方法3】使用 uv 加速安装"
echo "uv pip install flash-attn"
echo ""

echo "=========================================="
echo "安装完成后，运行以下命令验证："
echo "python check_flash_attention.py"
echo "=========================================="
