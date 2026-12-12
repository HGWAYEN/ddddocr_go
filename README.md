# ddddocr_go

基于 [sml2h3/ddddocr](https://github.com/sml2h3/ddddocr) 的 Go 语言完整重构版本，提供 **OCR 文字识别**、**YOLOX 目标检测**、**纯 Go 滑块匹配与缺口比较**、**HSV 颜色过滤**、**自定义模型与字符集加载**，以及兼容原 Python 版本的 **HTTP REST API & MCP 服务**。

## 特性亮点

- **零 OpenCV / GoCV 依赖**：HSV 颜色过滤、单通道灰度 Lanczos3 / 双线性缩放（带 `sync.Pool` 缓冲复用）、PNG 透明背景修复、自动去边框/左右补边、Canny 边缘检测、积分图优化 `TM_CCOEFF_NORMED` 模板匹配、形态学闭/开运算与连通域分析全部为纯 Go 实现。
- **高兼容 & 零拷贝 ONNX 推理**：基于 `github.com/yalue/onnxruntime_go` 运行时动态加载 Microsoft ONNX Runtime 共享库（无需编译期链接 `libonnxruntime`），支持 CPU / CUDA / CoreML，支持输出张量零拷贝原地解码，单图纯推理低至 **5–10 ms**。
- **高精度解码与双模型融合**：支持 **双模型置信度融合 (`WithEnsemble`)**、**CTC Prefix Beam Search (`WithBeamWidth`)**、**定长约束 (`WithExpectedLength`)**、**低置信度伪字符过滤 (`WithMinCharConfidence`)** 及 **字符集范围限制**，在复杂模糊/干扰线数据集上整串准确率可达 **93%–98.7%**。
- **开箱即用的 Go 库设计**：独立 Go Module (`github.com/HGWAYEN/ddddocr_go`)，根包 `ddddocr` 提供函数式选项 (Functional Options) API，天然并发安全，支持单次调用级覆盖字符集与预处理参数而不污染共享实例。
- **内置 HTTP API / MCP 服务 & CLI**：基于 Go 标准库 `net/http`，无第三方 Web 框架依赖，可直接挂载 `svc.Handler()` 到任意现有 Go 服务。

---

## 安装与环境准备

### 1. 在 Go 项目中引入

```bash
go get github.com/HGWAYEN/ddddocr_go
```

### 2. 准备 ONNX Runtime 共享库（仅 OCR / 目标检测需要；滑块功能无需）

> 滑块匹配与缺口比较 (`ddddocr.NewSlide()`) 为 100% 纯 Go 实现，**无需** ONNX Runtime 与 `.onnx` 模型文件。

OCR 与目标检测需要对应平台的 ONNX Runtime 共享库：
- **macOS**: `libonnxruntime.dylib`
- **Linux**: `libonnxruntime.so`
- **Windows**: `onnxruntime.dll`

库路径查找优先级：
1. 初始化选项：`ddddocr.WithSharedLibraryPath("/path/to/libonnxruntime.dylib")`
2. 全局设置：`ddddocr.SetSharedLibraryPath("/path/to/libonnxruntime.dylib")`
3. 环境变量：`ONNXRUNTIME_LIB_PATH` 或 `DDDDOCR_ONNXRUNTIME_LIB`
4. 自动搜索：可执行文件目录、`./lib`、`/opt/homebrew/lib`、`/usr/local/lib` 等常见路径

### 3. 准备 ONNX 模型文件

本仓库为保持 Go Module 轻量未直接打包大体积 `.onnx` 二进制模型。请从原仓库 [sml2h3/ddddocr](https://github.com/sml2h3/ddddocr/tree/master/ddddocr) 获取模型文件并放入 `./models/` 目录（或任意自定义目录）：

| 模型文件 | 用途 | 对应选项 |
|---|---|---|
| `common.onnx` | Beta OCR 模型（**默认优先**，精度更高、速度更快） | 默认 / `ddddocr.WithBeta()` |
| `common_old.onnx` | 经典轻量 OCR 模型（当 `common.onnx` 不存在时自动回退） | `ddddocr.WithOld()` |
| `common_det.onnx` | YOLOX 目标检测模型 | `ddddocr.WithDetOnly()` / `ddddocr.WithDet(true)` |

模型加载方式：
- 自动发现：`WithModelDir("./models")` → 环境变量 `DDDDOCR_MODEL_DIR` → `./`、`./models`、`./ddddocr`、`../ddddocr`
- 显式路径：`WithOCRModelPath(...)` / `WithDetModelPath(...)`
- 内存嵌入（适合单文件二进制部署）：`WithOCRModelBytes(bytes)` / `WithDetModelBytes(bytes)` 配合 `//go:embed`

---

## 快速开始

### 基础 OCR 识别

```go
package main

import (
	"fmt"
	"log"
	"os"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

func main() {
	ocr, err := ddddocr.New(
		ddddocr.WithModelDir("./models"),
		// 可选：显式指定 ONNX Runtime 路径或切换 Beta 模型
		// ddddocr.WithSharedLibraryPath("/usr/local/lib/libonnxruntime.so"),
		// ddddocr.WithBeta(),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer ocr.Close()

	imgBytes, err := os.ReadFile("sample.png")
	if err != nil {
		log.Fatal(err)
	}

	// 普通识别
	text, err := ocr.Classification(imgBytes)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("Text:", text)

	// 带颜色过滤、PNG 透明背景修复、单次字符范围限制（并发安全）
	textFiltered, err := ocr.Classification(
		imgBytes,
		ddddocr.WithPNGFix(true),
		ddddocr.WithColorFilter("green"),
		ddddocr.WithCharsetRangePreset(ddddocr.RangeAlphanumeric),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("Filtered:", textFiltered)

	// 获取概率分布与置信度
	prob, err := ocr.ClassificationWithProbability(imgBytes)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Text=%s Confidence=%.4f\n", prob.Text, prob.Confidence)
}
```

### 使用 `//go:embed` 内嵌模型为单文件二进制

```go
package main

import (
	_ "embed"
	"fmt"
	"log"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

//go:embed models/common_old.onnx
var ocrModelBytes []byte

func main() {
	ocr, err := ddddocr.New(ddddocr.WithOCRModelBytes(ocrModelBytes))
	if err != nil {
		log.Fatal(err)
	}
	defer ocr.Close()

	text, err := ocr.ClassificationFile("sample.png")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(text)
}
```

### 高精度模式：双模型置信度融合 + CTC Beam Search

当需要更高识别准确率时，可开启双模型融合（`WithEnsemble()`，优先跑 `common.onnx`，仅在单字符置信度低于阈值 `0.95` 时零重采样复核 `common_old.onnx`），并按需组合定长约束或低置信度过滤：

```go
ocr, err := ddddocr.New(
	ddddocr.WithModelDir("./models"),
	ddddocr.WithEnsemble(), // 默认阈值 0.95，也可用 WithEnsembleThreshold(0.98)
)
if err != nil {
	log.Fatal(err)
}
defer ocr.Close()

// 无先验直接识别（自动低置信度兜底）
text, err := ocr.Classification(imgBytes)

// 定长 + 限定字符范围（自动启用 CTC Prefix Beam Search）
text5, err := ocr.Classification(
	imgBytes,
	ddddocr.WithCharsetRangePreset(ddddocr.RangeLowercaseDigits),
	ddddocr.WithExpectedLength(5),
)

// 去除干扰线导致的低置信度伪字符
textClean, err := ocr.Classification(imgBytes, ddddocr.WithMinCharConfidence(0.55))
```

### 公开数据集实测表现

在两个真实公开标注数据集上（Apple Silicon 单线程 CPU，含预处理+推理）实测结果：

| 数据集 | 配置 | 整串准确率 (CI) | 单字符准确率 | 平均耗时 |
|---|---|---:|---:|---:|
| Kaggle 5 位模糊+干扰线 (1,070 张) | `common.onnx`（单模型默认） | 83.36% | 96.60% | 8.5 ms/img |
| Kaggle 5 位模糊+干扰线 (1,070 张) | `WithEnsemble()`（无任何提示） | **93.08%** (+9.7%) | **98.60%** | 10.5–13.2 ms/img |
| Kaggle 5 位模糊+干扰线 (1,070 张) | `WithEnsemble()` + `Range` | **94.02%** (+10.7%) | **98.77%** | 10.3 ms/img |
| Kaggle 5 位模糊+干扰线 (1,070 张) | `WithEnsemble()` + `Range` + `ExpectedLen(5)` | **98.69%** (+15.3%) | **99.74%** | 12.7 ms/img |
| LCSD 4 位字母数字 (500 张) | `common.onnx`（单模型默认） | 97.20% | 99.25% | 5.5 ms/img |
| LCSD 4 位字母数字 (500 张) | `WithEnsemble()` + `ExpectedLen(4)` | **98.40%** (+1.2%) | **99.60%** | 8.5 ms/img |

### 目标检测 (YOLOX)

```go
det, err := ddddocr.New(
	ddddocr.WithDetOnly(),
	ddddocr.WithModelDir("./models"),
)
if err != nil {
	log.Fatal(err)
}
defer det.Close()

bboxes, err := det.DetectionFile("image.png")
if err != nil {
	log.Fatal(err)
}
for _, box := range bboxes {
	fmt.Printf("x1=%d y1=%d x2=%d y2=%d\n", box.XMin(), box.YMin(), box.XMax(), box.YMax())
}
```

### 滑块匹配与缺口比较（纯 Go，零模型依赖）

```go
slide := ddddocr.NewSlide()

// 边缘检测匹配 (simpleTarget = false) 或直接模板匹配 (simpleTarget = true)
matchRes, err := slide.SlideMatch(targetBytes, backgroundBytes, false)
if err != nil {
	log.Fatal(err)
}
fmt.Printf("Match: x=%d y=%d\n", matchRes.TargetX, matchRes.TargetY)

// 带坑位图 vs 完整背景图
compRes, err := slide.SlideComparison(notchedBytes, fullBackgroundBytes)
if err != nil {
	log.Fatal(err)
}
fmt.Printf("Gap: x=%d y=%d\n", compRes.TargetX, compRes.TargetY)
```

### 自定义模型与字符集

```go
ocr, err := ddddocr.New(
	ddddocr.WithCustomModel("./my_model.onnx", "./charsets.json"),
)
// 或从内存字节加载：
// ocr, err := ddddocr.New(ddddocr.WithCustomModelBytes(onnxBytes, charsetJSON))
```

### 字符集范围限制

内置预设常量与原版 `set_ranges(0..7)` 一致：

| 常量 | 数值 | 含义 |
|---|---|---|
| `ddddocr.RangeDigits` | `0` | 纯数字 `0-9` |
| `ddddocr.RangeLowercase` | `1` | 纯小写英文 `a-z` |
| `ddddocr.RangeUppercase` | `2` | 纯大写英文 `A-Z` |
| `ddddocr.RangeLetters` | `3` | 大小写英文 |
| `ddddocr.RangeLowercaseDigits` | `4` | 小写英文 + 数字 |
| `ddddocr.RangeUppercaseDigits` | `5` | 大写英文 + 数字 |
| `ddddocr.RangeAlphanumeric` | `6` | 大小写英文 + 数字 |
| `ddddocr.RangeNonAlphanumeric` | `7` | 默认字符集去除英文字母和数字 |

支持实例级设置（`ocr.SetRanges("0123456789+-*/")`、`ocr.SetRangesPreset(ddddocr.RangeDigits)`）与单次调用级设置（`ddddocr.WithCharsetRange("0123456789")`），后者不修改共享实例状态，适合高并发场景。

---

## CLI 与 HTTP / MCP 服务

```bash
# OCR 识别
go run ./cmd/ddddocr ocr --model-dir ./models sample.png

# 使用 beta 模型与颜色过滤
go run ./cmd/ddddocr ocr --model-dir ./models --beta --colors green sample.png

# 目标检测
go run ./cmd/ddddocr det --model-dir ./models sample.png

# 滑块匹配 / 滑块比较
go run ./cmd/ddddocr slide-match target.png background.png
go run ./cmd/ddddocr slide-comparison notched.png background.png

# 启动 HTTP API & MCP 服务（接口与 Python FastAPI 版本保持兼容）
go run ./cmd/ddddocr api --host 0.0.0.0 --port 8000 --model-dir ./models --ocr=true --det=true
```

HTTP API 主要接口：
- `GET /health`、`GET /status`
- `POST /initialize`、`POST /switch-model`、`POST /toggle-feature`
- `POST /ocr`、`POST /detect`、`POST /slide-match`、`POST /slide-comparison`
- `GET /mcp/capabilities`、`POST /mcp/call`

也可直接嵌入现有 Go HTTP 服务：

```go
svc := api.NewService(api.ServerOptions{ModelDir: "./models"})
defer svc.Close()
http.ListenAndServe(":8000", svc.Handler())
```

---

## 目录结构

```text
.
├── go.mod / go.sum
├── ddddocr.go              # DdddOcr 统一入口（并发安全）
├── options.go              # Functional Options 配置
├── errors.go               # 结构化错误定义
├── image_io.go             # 多格式图片解码 (PNG/JPEG/WEBP/BMP/GIF/TIFF)、Base64 与尺寸校验
├── runtime.go              # ONNX Runtime 初始化、库路径/模型自动发现、Session 接口
├── ocr.go                  # OCR 引擎（预处理、推理、CTC 解码、Softmax 概率）
├── detection.go            # YOLOX 目标检测引擎（Letterbox、后处理、NMS）
├── slide.go                # 纯 Go 滑块引擎（Canny、TM_CCOEFF_NORMED、形态学、连通域）
├── charset/                # 8210 字符集表（old / beta）与范围管理器
├── preprocessing/          # 纯 Go HSV 颜色过滤与图像处理（Lanczos3、双线性、二值化等）
├── api/                    # 标准库 HTTP REST API + MCP 协议服务
├── cmd/ddddocr/            # CLI 命令行与服务端入口
└── examples/               # basic_ocr / detector / slide 示例程序
```

## 测试

```bash
# 运行全部单元测试（无需 ONNX Runtime）
go test -v -race ./...

# 运行包含真实 ONNX 模型的集成测试
ONNXRUNTIME_LIB_PATH=/path/to/libonnxruntime.dylib go test -v -race ./...
```

## 开源协议与致谢

- 基于 [sml2h3/ddddocr](https://github.com/sml2h3/ddddocr) 重构，采用 [MIT License](LICENSE)。
