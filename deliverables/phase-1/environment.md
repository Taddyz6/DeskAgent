# 开发环境配置与排错

[检查与结果](./) · [依赖清单](locks/)

## 复用现有环境

目标环境为 Intel macOS 14.8.7、x86_64、CPython 3.11.4。已有可用环境时直接运行下列检查，保留原来的依赖与权限。脚本从所在目录读取配套清单，项目检查从当前目录读取源码。

~~~sh
uname -m
.venv/bin/python --version
.venv/bin/python -I -B -m pip check
.venv/bin/python -I -B deliverables/phase-1/check_tools.py
.venv/bin/python -I -B deliverables/phase-1/check_project.py
.venv-native/bin/python -I -B deliverables/phase-1/check_native.py
~~~

## 在新机器上创建环境

以下步骤只用于首次安装。请从可信项目根目录执行，确保两个新环境目录均未使用。依赖按原 Intel Mac 环境固定，软件包源需提供对应制品。

### 主环境

主环境使用 MSS 10.2.0、Pillow 13.0.0、NumPy 2.2.6、OpenCV 4.11.0.86 和 pynput 1.8.2。模拟输入不操作桌面。

~~~sh
KIT="$PWD/deliverables/phase-1"
python3.11 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install --only-binary=:all: \
    -r "$KIT/locks/requirements-dev.txt" \
    -r "$KIT/locks/requirements.txt"
"$PY" -m pip install --no-build-isolation --no-deps -e .
"$PY" -m pip check
"$PY" -I -B "$KIT/check_tools.py"
"$PY" -I -B "$KIT/check_project.py"
~~~

### 独立的 PyAutoGUI 环境

将 PyAutoGUI 0.9.54 及其原生后端放入单独环境，避免改变主环境。使用配套约束文件校验依赖。

~~~sh
KIT="$PWD/deliverables/phase-1"
python3.11 -m venv .venv-native
NATIVE="$PWD/.venv-native/bin/python"
LOCK="$KIT/locks/pyautogui-0.9.54-constraints.txt"
SRC=pyautogui,pyscreeze,mouseinfo,pygetwindow,pyrect,pytweening
"$NATIVE" -m pip install --only-binary=:all: \
    -c "$KIT/locks/requirements-dev.txt" setuptools wheel packaging
"$NATIVE" -m pip install --no-build-isolation --only-binary=:all: \
    --no-binary="$SRC" --require-hashes -r "$LOCK"
"$NATIVE" -m pip check
"$NATIVE" -I -B "$KIT/check_native.py"
~~~

## 常见问题

| 现象 | 排查和处理 |
| --- | --- |
| 安装时找不到匹配的制品 | 检查解释器确为 3.11，架构为 x86_64，软件包源能提供对应 macOS 文件。在其他平台单独建环境验证。 |
| 依赖一致性检查通过，版本检查仍失败 | 先核对当前解释器路径和使用的清单。依赖关系成立不代表所有固定版本都已安装。 |
| 项目检查提示缺少文件 | 切回含有 src、scripts 和 tests 的仓库根目录，保留脚本旁的 locks 子目录。 |
| 权限预检显示 BLOCKED | 保留该状态，继续离线测试。相关桌面能力需在获准的专用会话中另行验证。 |
| 原生依赖校验失败 | 确认使用独立环境及配套清单，检查软件包来源和平台。制品不匹配时停止安装并核对版本。 |
