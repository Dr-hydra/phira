# Phira Vulkan

本分支在 Android、Windows 和桌面 Linux 使用 wgpu 的 Vulkan 后端。应用名为 Phira Vulkan，安卓包名为 `org.phira.vulkan`，可以与原版共存。安装包只含 `arm64-v8a`，需要 Android 7.0 或更新版本以及可用的 Vulkan 图形驱动。游戏不会自动退回 OpenGL。

## 在 Windows 构建 APK

已验证的构建环境为 PowerShell 7、Rust stable、JDK 21、Android SDK Command-line Tools、Build Tools 36.0.0、NDK 27.2.12479018 和 CMake 3.22.1。SDK 还需安装一个 Android 平台。首次构建时，Cargo 获取项目依赖及上游的 FFmpeg 静态库，打包脚本通过 GitHub CLI 下载 [Phira 0.8.3 的 ARM64 APK](https://github.com/TeamFlos/phira/releases/tag/v0.8.3)。如果本机已有该文件，可通过 `-BaseApk` 指定路径。

```powershell
rustup target add aarch64-linux-android --toolchain stable
./scripts/build-android-vulkan.ps1 -Sdk C:\Android\Sdk
```

生成的安装包位于 `dist/Phira-Vulkan-arm64-v8a.apk`。打包脚本复用上游 APK 的 Android Activity、资源、DEX 和 C++ 运行库，替换 `libphira.so`，更新应用标识、权限、Provider 和 Vulkan 需求。脚本检查 APK 签名、16 KiB 对齐及启动入口。只需要重新打包时可运行 `scripts/package-android-vulkan.ps1`。

默认缓存目录为 `$env:LOCALAPPDATA/PhiraVulkan/android`，可用 `-CacheDir` 指定。该目录下的 `phira-vulkan-debug.p12` 是自动生成的本地调试密钥。保留它便于覆盖安装后续测试版。请勿提交密钥或将它用于分发签名。

## 安装与验证

```powershell
adb devices -l
$serial = '填入目标设备序列号'
adb -s $serial install -r dist/Phira-Vulkan-arm64-v8a.apk
adb -s $serial shell am start -W -n org.phira.vulkan/org.flos.phira.MainActivity
adb -s $serial logcat -d -s Phira:I | Select-String 'Phira renderer: Vulkan'
```

启动后检查日志中的设备名。进入本地曲库导入含视频的谱面，检查视频、音符、粒子、文字及判定线的位置，并确认切到后台再恢复后可以继续操作。

```powershell
cargo +stable test --locked -p phira -p prpr --lib --features video
cargo +stable test --locked -p miniquad --lib
# 在具有 Vulkan 设备的环境中额外验证 MSAA、裁剪、绘制顺序和像素读回
cargo +stable test --locked -p miniquad --lib -- --include-ignored
```

## 实现范围

- `vendor/miniquad` 基于 [Mivik/prpr-miniquad 138679c](https://github.com/Mivik/prpr-miniquad/tree/138679c)，保留原 MIT / Apache-2.0 许可证。工作区的 Cargo patch 让 macroquad 和 prpr 共用同一份渲染上下文。
- `src/vk` 负责 Vulkan 设备、窗口呈现、纹理、模板缓冲、MSAA 和后处理。离屏目标保留原有纹理坐标方向，呈现时翻转一次。视频亮度与色度平面各用一张 R8 纹理。
- 着色器转换覆盖游戏内置材质及常用 GLSL ES 1.00 谱面写法。第三方着色器使用特殊预处理、扩展指令或不受支持的 GLSL 语法时可能无法加载。
- 其他平台沿用上游图形后端。此构建使用公开源码，没有启用上游私有构建选项。

## 性能与回归测试

Vulkan 以单位矩形绘制仿射音符。每个实例传入 44 字节的中心、半轴、UV 和颜色，同一图层与纹理的实例保持插入顺序，单次最多绘制 32,768 个。透视四边形按原位置穿插绘制。装饰音符的局部参数在首次绘制后缓存，判定线变换、遮挡、翻转和颜色仍逐帧计算。带动画、倾斜、淡入淡出或控制曲线的场景走通用路径。

后端复用图像绑定组和动态偏移 uniform，按需扩展流式缓冲区。采样过的图像在更新前提交已有工作，防止前一个批次读到新纹理。纹理删除、更换视图或采样状态变化时会清理对应缓存。

用 Python 3.10+ 生成可导入的静音压力谱。脚本只使用标准库，默认输出到 `benchmark-charts` 并跳过同名文件。

```powershell
python scripts/generate-benchmark-charts.py --output benchmark-charts
```

| 谱面 | 负载 | 建议采样时间（秒） |
| --- | --- | --- |
| VK-Stress | 每秒 768 次真实判定，共 49,152 个点按 | 6–25 |
| VK-Overdraw | 同屏 1,000 / 5,000 / 12,000 / 24,000 个动态装饰音符 | 7–15 / 21–29 / 35–43 / 53–58 |
| VK-Limit | 同屏 48,000 / 72,000 / 96,000 个动态装饰音符 | 6–14 / 18–26 / 30–38 |

后两张谱面额外包含每秒 32 个真实点按。比较时保持分辨率、刷新率、资源包、画质、粒子和播放速度一致，单独为每张谱启用 Auto。相同时间窗内对照 Android SurfaceFlinger 中游戏 SurfaceView 的实际呈现间隔，同时记录 CPU 时间和内存。达到显示刷新率上限时，帧率无法体现剩余性能。应分别报告官方版与采用相同游戏侧算法的后端对照结果，区分模拟器和真机。

### 大型 RPE 谱面

固定位置的非长按音符可以跳过每帧动画更新。若可见时间只对应一次从透明到可见的跳变，按时间顺序处理跨过的关键帧。倒退和重开会同步更新可见状态。连续变化的透明度、位移与长按粒子仍走原有更新逻辑。

Auto 对同一帧触发的同类内置点按、滑键和划键音效合并混音，每种声音的增益按次数相加，单次最多计入原音效缓冲容量。极密集段的音效重叠和听感可能改变。判定、计分、粒子和自定义音效仍逐个处理。手动游玩不合并打击音。

加载页面按设备物理屏幕和居中裁剪需要选择封面纹理尺寸，预留 12.5% 余量并遵守设备纹理上限。封面解码、缩放与模糊在后台完成。该处理不修改原谱、游戏渲染分辨率或谱内视频。公开构建还会在解析完成后释放谱面原始字节。
