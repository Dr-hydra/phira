# Phira Vulkan

本分支在 Android、Windows 和桌面 Linux 上通过 Rust 的 `ash` 绑定直接调用 Vulkan。应用名为 Phira Vulkan，安卓包名为 `org.phira.vulkan`，可以与原版共存。安装包只含 `arm64-v8a`，需要 Android 7.0 或更新版本以及可用的 Vulkan 图形驱动。游戏不会自动退回 OpenGL。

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

启动后检查日志中的设备名和 `(ash, driver …)` 标识。进入本地曲库导入含视频的谱面，检查视频、音符、粒子、文字及判定线的位置，并确认切到后台再恢复后可以继续操作。分别在低画质开关的两个状态下进入游戏。关闭低画质会启用 MSAA，需额外检查带自定义特效的谱面、暂停菜单和全屏提示框。

```powershell
cargo +stable test --locked -p phira -p prpr --lib --features video
cargo +stable test --locked -p miniquad --lib
# 在具有 Vulkan 设备的环境中额外验证 MSAA、模板裁剪、查表、按时间切换特效、纹理滤波和像素读回
cargo +stable test --locked -p miniquad --lib -- --include-ignored --test-threads=1
# 检查 Android 渲染后端的直接依赖
cargo +stable tree --locked -p miniquad --target aarch64-linux-android --depth 1
# 直接在指定的 ARM64 安卓设备上运行同一套离屏测试，无需安装或启动游戏
./scripts/build-android-vulkan.ps1 -Sdk C:\Android\Sdk -TestRendererOn $serial
```

## 实现范围

- `vendor/miniquad` 基于 [Mivik/prpr-miniquad 138679c](https://github.com/Mivik/prpr-miniquad/tree/138679c)，保留原 MIT / Apache-2.0 许可证。工作区的 Cargo patch 让 macroquad 和 prpr 共用同一份渲染上下文。
- `src/vk` 负责 Vulkan 设备、窗口呈现、纹理、模板缓冲、MSAA 和后处理。离屏目标保留原有纹理坐标方向，呈现时翻转一次。视频亮度与色度平面各用一张 R8 纹理。Android 重建窗口时保留设备和游戏资源，按交换链图像分配呈现信号量。
- `shader.rs` 把游戏内置材质和谱面常用的 GLSL ES 1.00 写法转换为 Vulkan GLSL，使用 Naga 验证并生成 SPIR-V。在设备支持时，`shader/lookup.rs` 将满足条件的大型常量分支树转换成只读查表。转换条件不满足时沿用原着色器。第三方着色器使用特殊预处理、扩展指令或不受支持的 GLSL 语法时可能无法加载。
- 其他平台沿用上游图形后端。此构建使用公开源码，没有启用上游私有构建选项。

## 判定模式

在「设置 → 谱面 → 判定模式」选择手动游玩的规则。首次安装和旧版升级都默认使用 Phira。选择 Phigros 后，选曲页与结算页会标出所用模式，普通和课题成绩分别保存在本地，原有 Phira 纪录和在线最佳成绩独立保留。Auto、关闭特效和低倍速仍遵循原来的成绩保存规则。

以下数值以 Android 版 Phigros 4.2.0 的常规音符为参照。时间按实际经过的毫秒计算。点按和长按头的 Perfect、Good 使用严格小于的边界。只有点按过早才会出现 Bad，迟按超过 Good 范围会 Miss。

| 模式 | Perfect | Good 外缘 | 提前 Bad 外缘 | 得分 |
| --- | ---: | ---: | ---: | --- |
| Phigros 普通 | 80 ms | 180 ms | 220 ms | 准度占 90%，最高连击占 10% |
| Phigros 课题 | 40 ms + Δ | 90 ms + Δ | 140 ms + Δ | 完全按准度计分 |

Δ 为最近最多 10 帧耗时均值的一半。例如稳定 60 FPS 时约为 8.33 ms。两种模式下 Good 都按 65% 计算。课题档只改变判定和单曲计分，选曲、练习、重试均沿用 Phira 的流程。

- 点按按判定线方向计算距离，靠近横向边缘时提前 Bad 范围收窄。时间接近的多押还会参考手指到判定线的垂直距离。一次按下最多触发一个蓝键或长按头。
- 长按头在提前 Bad 区间按住可以等到 Good 范围开始。中途可换手，连续 4 帧失去覆盖会断，在尾端剩余不足 220 ms 时计分。长条画面保留至结束。
- 黄键在前后 100 ms 内接触即可。红键的滑动窗口为 Perfect 范围的 1.75 倍，沿同一方向连续滑动只判一次，减速或转向后可再次触发。两种键只有 Perfect 和 Miss。
- 两种 Phigros 模式都有黄键保护。在同一判定范围内，点到前面的黄键时，这次按下不会提前打到后面的蓝键或长条头。每颗黄键最多挡一次，滑过或按住接到黄键不消耗这次保护。黄蓝同拍可以一指同时接住，黄键已经过线且下一键更接近当前时刻时，点按也会让给下一键。

结算页的「误差」显示点按和成功长按头相对谱面时刻的偏差标准差。黄键、红键和 Miss 不参与计算。恒定的早按或迟按也可能得到接近零的标准差。

触摸采样、音频同步和屏幕 DPI 由 Phira 与设备提供。谱面的镜像、变速和自定义判定宽度仍生效。可以用 `cargo +stable test --locked -p prpr -p phira --features video --lib` 运行判定边界、组合输入及存档兼容测试。

## 性能与回归测试

Vulkan 以单位矩形绘制仿射音符。每个实例传入 44 字节的中心、半轴、UV 和颜色，同一图层与纹理的实例保持插入顺序，单次最多绘制 32,768 个。透视四边形按原位置穿插绘制。装饰音符的局部参数在首次绘制后缓存，判定线变换、遮挡、翻转和颜色仍逐帧计算。带动画、倾斜、淡入淡出或控制曲线的场景走通用路径。

后端轮换使用两组命令缓冲区、描述符池和持续映射的上传内存。每组资源在对应的栅栏完成后才复用。音符实例直接从批次写入上传内存，容量不足时追加新页。纹理采样、更新和读回之间使用显式屏障。删除或替换的资源会保留到最后一次引用它们的提交完成。

后处理按需启用深度和模板附件。MSAA 在绘制通道中直接解析到当前输出纹理，避免部分 Adreno 设备上单独空通道解析导致的黑屏。完整覆盖目标的全局特效可省去旧颜色读取。全屏不透明输出可直接交给呈现通道，后续还有界面叠加时再复制到屏幕缓冲。独立视口和离屏预览仍走常规合成。

载入谱面时，后台线程提前创建特效使用的颜色管线。首次绘制时若编译尚未完成，渲染线程会等待对应结果。相同着色器源码、资源布局和顶点输入可以复用已编译管线。对包含纹理采样的简单计数循环，只有在验证过的中间表示中能证明整段着色器的每个循环都有固定上限时，才会省去额外的循环计数器。分支查表和循环优化均保留原始分辨率与浮点精度，驱动编译路径变化可能产生少量色阶差异。

默认日志保留 Naga 的警告和错误，避免在加载大型着色器时逐条输出表达式解析过程。排查编译问题时可以显式设置 `RUST_LOG=naga=debug,info`，恢复详细输出。测量载入耗时前应撤销这个调试设置。

### 分时特效

部分谱面把多个场景写进同一个片元着色器，再用 `time` 选择当前场景。即使没有执行其他场景的代码，大型程序也可能增加寄存器压力。在这类特效中，`shader/timeline.rs` 从已验证的 Naga 中间表示识别对时间常量的比较，保留重叠区间内的所有相关分支，删除该区间内确定不会执行的代码。原始时间仍会逐帧传入，动画、采样次数、分辨率和浮点精度保持不变。

为控制后台编译开销，只有大型程序会尝试分段。每个材质最多额外编译五个版本，删除的表达式不足两成时跳过该段。工作线程按时间顺序编译，绘制时根据当前实际传入的 `time` 选择已经就绪的管线。尚未就绪、验证失败、找不到对应时间段或时间值无效时，继续使用完整着色器。跳转、暂停和重开不依赖上一次选择的区间。不同管线的驱动优化可能使局部亮度或颜色略有差异。

对于用 `texture2D(screenTexture, vec2(…)/screenSize)` 在相邻像素中存储数据的特效，后端在同一张单层纹理上增加一个最近邻采样器。输入尺寸匹配且坐标正好是像素中心时读取单个像素，避免相邻值混入标志位、位置等数据。分数坐标仍沿用原滤波方式。

调试时可检查 `adb logcat -s Phira:I SAPP:I` 中的 `Vulkan effect pipeline ready`。在同一分辨率和画质下，对照分支切换前后及回退时的图像，重点检查含长按、打击反馈和多层滤镜的片段。GPU 时间戳只反映对应绘制命令的开销。评估实际帧率时，还需记录游戏 SurfaceView 的呈现时间戳。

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
