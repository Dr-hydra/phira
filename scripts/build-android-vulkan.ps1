#Requires -Version 7.0
<#
.SYNOPSIS
    Builds the ARM64 Vulkan library and packages a locally signed Android APK on Windows.
.PARAMETER TestRendererOn
    Run only the standalone Vulkan tests on this ADB serial. Does not install
    or start the game. The test binary is removed after the run.
.EXAMPLE
    ./scripts/build-android-vulkan.ps1 -Sdk C:\Android\Sdk
.EXAMPLE
    ./scripts/build-android-vulkan.ps1 -Sdk C:\Android\Sdk -TestRendererOn emulator-5554
#>
[CmdletBinding()]
param(
    [string] $Sdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { $env:ANDROID_SDK_ROOT }),
    [string] $Ndk = $env:ANDROID_NDK_HOME,
    [string] $Toolchain = 'stable',
    [string] $Output = "$PSScriptRoot/../dist/Phira-Vulkan-arm64-v8a.apk",
    [string] $CacheDir = "$env:LOCALAPPDATA/PhiraVulkan/android",
    [string] $BaseApk,
    [string] $TestRendererOn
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
$action = if ($TestRendererOn) {
    $build.RedirectStandardOutput = $true
    @('test', '-p', 'miniquad', '--no-run', '--message-format=json-render-diagnostics')
} else {
    @('build', '-p', 'phira')
}
foreach ($arg in ($action + @('--release', '--locked', '--target', $triple, '--target-dir', $targetDir, '--lib'))) {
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
if ($TestRendererOn) {
    # Select the executable Cargo actually built, even if older binaries remain.
    $testBinary = $null
    while ($null -ne ($line = $process.StandardOutput.ReadLine())) {
        $message = ConvertFrom-Json -InputObject $line
        if ($message.reason -eq 'compiler-artifact' -and $message.target.name -eq 'miniquad' -and $message.profile.test -and $message.executable) {
            $testBinary = $message.executable
        }
    }
}
$process.WaitForExit()
if ($process.ExitCode -ne 0) { throw "Android build failed with exit code $($process.ExitCode)" }
if ($TestRendererOn) {
    if (!$testBinary) { throw 'Cargo returned no miniquad test executable.' }
    $adb = if (Get-Command adb -ErrorAction SilentlyContinue) { 'adb' } else { "$Sdk/platform-tools/adb.exe" }
    $remote = '/data/local/tmp/phira-vk-' + [Guid]::NewGuid().ToString('N')
    try {
        & $adb -s $TestRendererOn push $testBinary $remote
        if ($LASTEXITCODE) { throw 'ADB could not copy the Vulkan tests.' }
        & $adb -s $TestRendererOn shell "chmod 700 $remote && $remote --include-ignored --test-threads=1 --nocapture"
        if ($LASTEXITCODE) { throw "Android Vulkan tests failed with exit code $LASTEXITCODE" }
    } finally {
        & $adb -s $TestRendererOn shell rm -f $remote
    }
    return
}
& "$PSScriptRoot/package-android-vulkan.ps1" -Sdk $Sdk -Library "$targetDir/$triple/release/libphira.so" -Output $Output -CacheDir $CacheDir -BaseApk $BaseApk
