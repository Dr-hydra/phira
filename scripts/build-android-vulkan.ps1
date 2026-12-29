#Requires -Version 7.0
<#
.SYNOPSIS
    Builds the ARM64 Vulkan library and packages a locally signed Android APK on Windows.
.EXAMPLE
    ./scripts/build-android-vulkan.ps1 -Sdk C:\Android\Sdk
#>
[CmdletBinding()]
param(
    [string] $Sdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { $env:ANDROID_SDK_ROOT }),
    [string] $Ndk = $env:ANDROID_NDK_HOME,
    [string] $Toolchain = 'stable',
    [string] $Output = "$PSScriptRoot/../dist/Phira-Vulkan-arm64-v8a.apk",
    [string] $CacheDir = "$env:LOCALAPPDATA/PhiraVulkan/android",
    [string] $BaseApk
)
$ErrorActionPreference = 'Stop'
if (!$Sdk) { $Sdk = "$env:LOCALAPPDATA/Android/Sdk" }
$Sdk = (Get-Item -LiteralPath $Sdk).FullName
function Get-AndroidToolVersionDirectory([string] $Root) {
    Get-ChildItem -LiteralPath $Root -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -as [version] } |
        Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (!$Ndk) { $Ndk = Get-AndroidToolVersionDirectory "$Sdk/ndk" }
if (!$Ndk) { throw 'Provide -Ndk or install a side-by-side NDK in the Android SDK.' }
$Ndk = (Get-Item -LiteralPath $Ndk).FullName
$bin = "$Ndk\toolchains\llvm\prebuilt\windows-x86_64\bin"
$cmake = Get-AndroidToolVersionDirectory "$Sdk/cmake"
$targetDir = [IO.Path]::GetFullPath("$PSScriptRoot/../target")
$triple = 'aarch64-linux-android'
$flags = "--target=$($triple)24"
# Set target-specific compiler flags only for the lifetime of the Cargo process.
$build = [Diagnostics.ProcessStartInfo]::new('cargo')
$build.WorkingDirectory = [IO.Path]::GetFullPath("$PSScriptRoot/..")
$build.UseShellExecute = $false
if ($Toolchain) { $build.ArgumentList.Add("+$Toolchain") }
foreach ($arg in @('build', '--release', '--locked', '--target', $triple, '--target-dir', $targetDir, '-p', 'phira', '--lib')) {
    $build.ArgumentList.Add($arg)
}
$variables = @{
    ANDROID_HOME = $Sdk
    ANDROID_NDK_HOME = $Ndk
    PATH = "$bin;$env:PATH"
    CC_aarch64_linux_android = "$bin\clang.exe"
    CXX_aarch64_linux_android = "$bin\clang++.exe"
    CFLAGS_aarch64_linux_android = $flags
    CXXFLAGS_aarch64_linux_android = $flags
    AR_aarch64_linux_android = "$bin\llvm-ar.exe"
    RANLIB_aarch64_linux_android = "$bin\llvm-ranlib.exe"
    CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = "$bin\clang.exe"
    CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-C link-arg=$flags -C link-arg=-Wl,-z,max-page-size=16384"
    CMAKE_TOOLCHAIN_FILE_aarch64_linux_android = "$Ndk\build\cmake\android.toolchain.cmake"
    CMAKE_GENERATOR = 'Ninja'
    ANDROID_PLATFORM = 'android-24'
    ANDROID_ABI = 'arm64-v8a'
}
if ($cmake) { $variables.PATH = "$bin;$cmake\bin;$env:PATH" }
foreach ($entry in $variables.GetEnumerator()) { $build.Environment[$entry.Key] = $entry.Value }
$process = [Diagnostics.Process]::Start($build)
$process.WaitForExit()
if ($process.ExitCode -ne 0) { throw "Android build failed with exit code $($process.ExitCode)" }
& "$PSScriptRoot/package-android-vulkan.ps1" -Sdk $Sdk -Library "$targetDir/$triple/release/libphira.so" -Output $Output -CacheDir $CacheDir -BaseApk $BaseApk
