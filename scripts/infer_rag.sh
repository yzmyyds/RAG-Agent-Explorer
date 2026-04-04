#!/bin/bash

# 1. 获取项目根目录
PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"

# 2. 核心修正：使用 `which python` 找到当前 a2_env 环境下的解释器
PYTHON_EXE=$(which python)
echo "✅ 使用环境中的 Python: $PYTHON_EXE"

# 3. 参数处理
REBUILD_FLAG=""
if [ "$1" == "rebuild" ]; then
    REBUILD_FLAG="--rebuild"
    echo "⚠️  注意：即将清理旧索引并重新扫描数据文件..."
fi

# 4. 执行 (使用上面找到的路径)
$PYTHON_EXE src/main.py $REBUILD_FLAG