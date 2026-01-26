#!/bin/bash

# 脚本功能：统计指定目录下所有 .json 文件的大小总和
# 使用方法：./count_json_size.sh [文件夹路径]

# 1. 获取目标目录，如果未指定则默认为当前目录
TARGET_DIR="${1:-.}"

# 2. 检查目录是否存在
if [ ! -d "$TARGET_DIR" ]; then
    echo "错误: 目录 '$TARGET_DIR' 不存在。"
    exit 1
fi

echo "正在统计 '$TARGET_DIR' 下所有 .json 文件的大小..."

# 3. 核心逻辑
# find: 查找文件
# xargs: 将文件名传递给 du
# du -k: 以 KB 为单位输出大小 (兼容性好)
# awk: 累加第一列的数值
TOTAL_KB=$(find "$TARGET_DIR" -type f -name "*.json" -print0 | xargs -0 du -k 2>/dev/null | awk '{sum += $1} END {print sum}')

# 4. 如果没有找到文件 (TOTAL_KB 为空)，设为 0
if [ -z "$TOTAL_KB" ]; then
    TOTAL_KB=0
fi

# 5. 单位转换与结果输出
if [ "$TOTAL_KB" -eq 0 ]; then
    echo "未找到 .json 文件。"
elif [ "$TOTAL_KB" -lt 1024 ]; then
    echo "总大小: ${TOTAL_KB} KB"
elif [ "$TOTAL_KB" -lt 1048576 ]; then
    # 转换为 MB (保留2位小数)
    TOTAL_MB=$(awk "BEGIN {printf \"%.2f\", $TOTAL_KB/1024}")
    echo "总大小: ${TOTAL_MB} MB"
else
    # 转换为 GB (保留2位小数)
    TOTAL_GB=$(awk "BEGIN {printf \"%.2f\", $TOTAL_KB/1048576}")
    echo "总大小: ${TOTAL_GB} GB"
fi
