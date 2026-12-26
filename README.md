# Light AI

Light AI 是一款在 Windows 本地运行的校园活动摄影工作台，支持 Nikon NEF 和 JPEG 的批量初筛、调色与导出。照片处理在本机完成。这个公开源码快照基于 v0.5.3。

## 使用流程

1. 导入照片或文件夹，等候代理图与自动分析完成。
2. 选择场馆或保留自动识别。使用「同场统一」减少相近连拍的明暗差，使用「通透」调节中间调与局部反差。导出前请复核人脸、舞台灯光和大屏高光。
3. 公众号标准档 JPG 的大小上限为 4,980,000 字节。精修可以导出 NEF 副本与同名 XMP，在 Lightroom Classic 中继续调整。不同显影引擎的结果会有差异，「通透」只影响本程序的预览与 JPG。

部分高效压缩 NEF 可能回退至内嵌 JPEG，具体来源见导出报告。程序不修改输入照片。

## 从源码运行

在 Windows 64 位、Python 3.14 环境中，在项目根目录打开 PowerShell，执行以下命令。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\app.py
```

运行 `./build.ps1` 可用 PyInstaller 构建目录版，程序入口为 `work/dist/Light AI/Light AI.exe`。分发时需要保留整个目录。

## 可选资源

- [人脸检测和主体分割模型](models/README.md) 可按需放入 models 目录。缺少 YuNet 时，依赖人脸检测的功能不可用。
- [水印设置](assets/watermarks/README.md) 支持自备透明 PNG、文字及团队水印。打包前放入本地资源，重新构建后生效。
- 内置调色库只含亮度、色彩等统计量、调色参数和通用场景标签。使用「学习配对」时，在同一子目录放一张 NEF 和一张同编号的无水印 JPG，至少准备 4 对。请勿提交私人照片、个人风格库、会话记录或导出结果。

## 运行测试

```powershell
.\.venv\Scripts\python.exe tests\test_v5.py
.\.venv\Scripts\python.exe tests\test_export_dialog.py
.\.venv\Scripts\python.exe tests\test_e2e_v2.py
.\.venv\Scripts\python.exe tests\test_stability.py
```

基础测试可使用合成数据。未提供本地样片时，部分真实 NEF 回归用例会跳过。第三方依赖与外部模型适用各自的许可条款。
