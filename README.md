# EdgeMap & Optical Flow 实时演示

这是一个基于 Python 和 HTML 的实时视频处理演示程序。它展示了如何使用 PyTorch 和 MPS (Metal Performance Shaders) 在 macOS 上加速图像处理。

## 功能

*   **实时视频流**：从摄像头捕获 RGB 视频。
*   **边缘检测 (Canny)**：使用 PyTorch (`kornia`) 在 MPS 上运行 Canny 边缘检测。
*   **光流 (Optical Flow)**：使用 PyTorch 在 MPS 上运行稠密光流算法 (Horn-Schunck 实现, 作为 TVL1 的实时替代)。
*   **同步显示**：RGB、Canny 和光流图像并排显示。
*   **实时控制**：通过 Web 界面实时调整 Canny 阈值。
*   **性能监控**：显示各处理阶段的耗时和帧率。

## 环境要求

*   macOS (支持 MPS)
*   Python 3.8+
*   依赖库: 见 `requirements.txt`

## 安装

1.  克隆代码库。
2.  安装依赖:
    ```bash
    pip install -r requirements.txt
    ```

## 运行

启动 Web 服务器:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

然后在浏览器中访问: `http://localhost:8000`

## 技术细节

*   **后端**: FastAPI + WebSocket
*   **前端**: HTML5 + JavaScript (WebSocket 接收 MJPEG/Base64 流)
*   **计算**:
    *   Canny: 使用 `kornia.filters.canny`。
    *   Optical Flow: 自定义实现的 Horn-Schunck 算法 (完全基于 PyTorch 张量运算)，运行于 MPS。
