#Requires -Version 7.0
<#
.SYNOPSIS
    Packages an already-built arm64 libphira.so with the official v0.8.3 Android shell.
.DESCRIPTION
    Requires a JDK and Android SDK with Build Tools, Command-line Tools and a platform.
    The first run downloads the shell via gh unless -BaseApk points to a local copy.
    Keep the local debug key in CacheDir to install future builds as updates.
.EXAMPLE
    ./scripts/package-android-vulkan.ps1 -Sdk C:\Android\Sdk -Library ./target/aarch64-linux-android/release/libphira.so
#>
[CmdletBinding()]
param(
    [string] $Sdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { $env:ANDROID_SDK_ROOT }),
    [string] $Library = "$PSScriptRoot/../target/aarch64-linux-android/release/libphira.so",
    [string] $Output = "$PSScriptRoot/../dist/Phira-Vulkan-arm64-v8a.apk",
    [string] $CacheDir = "$env:LOCALAPPDATA/PhiraVulkan/android",
    [string] $BaseApk
)

$ErrorActionPreference = 'Stop'
function Invoke-AndroidTool([string] $Executable, [string[]] $Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed (exit $LASTEXITCODE)" }
}

if (!$Sdk) { $Sdk = "$env:LOCALAPPDATA/Android/Sdk" }
$Library = (Get-Item -LiteralPath $Library).FullName
$CacheDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($CacheDir)
$Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$null = [IO.Directory]::CreateDirectory($CacheDir)
$null = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Output))

$tools = Get-ChildItem -LiteralPath "$Sdk/build-tools" -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1 -ExpandProperty FullName
$platform = Get-ChildItem -LiteralPath "$Sdk/platforms" -Directory |
    Where-Object { $_.Name -match '^android-\d+$' } |
    Sort-Object { [int]$_.Name.Substring(8) } -Descending | Select-Object -First 1 -ExpandProperty FullName
$cli = Get-ChildItem -LiteralPath "$Sdk/cmdline-tools" -Directory |
    Where-Object { Test-Path -LiteralPath "$($_.FullName)/lib/apkanalyzer-classpath.jar" } |
    Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
if (!$tools -or !$platform -or !$cli) { throw "Incomplete Android SDK at $Sdk (see Get-Help $PSCommandPath)" }
$java = if ($env:JAVA_HOME) { "$env:JAVA_HOME/bin/java.exe" } else { 'java' }
$keytool = if ($env:JAVA_HOME) { "$env:JAVA_HOME/bin/keytool.exe" } else { 'keytool' }
$signer = "$tools/lib/apksigner.jar"
$key = "$CacheDir/phira-vulkan-debug.p12"
$nativeEntry = 'lib/arm64-v8a/libphira.so'

if (!$BaseApk) {
    $asset = 'Phira-android-arm64-v8a-v0.8.3.apk'
    $BaseApk = Join-Path $CacheDir $asset
    if (!(Test-Path -LiteralPath $BaseApk)) {
        Invoke-AndroidTool gh @('release', 'download', 'v0.8.3', '--repo', 'TeamFlos/phira', '--pattern', $asset, '--dir', $CacheDir)
    }
}
$BaseApk = (Get-Item -LiteralPath $BaseApk).FullName
if ($Output -in @($BaseApk, $Library)) { throw 'The output must be different from both inputs.' }
Invoke-AndroidTool $java @('-jar', $signer, 'verify', $BaseApk) | Out-Null

# Keep the classes and resources in their original namespace. Only the application
# ID, app-specific permission and provider authority must be unique on the device.
# Call the analyzer directly so SDK paths containing spaces work on Windows.
$xml = (Invoke-AndroidTool $java @(
    "-Dcom.android.sdklib.toolsdir=$cli", '-Dstdout.encoding=UTF-8',
    '-classpath', "$cli/lib/apkanalyzer-classpath.jar", 'com.android.tools.apk.analyzer.ApkAnalyzerCli',
    'manifest', 'print', $BaseApk
)) -join "`n"
if (!$xml.Contains('package="org.flos.phira"') -or !$xml.Contains('android:versionName="0.8.3"')) {
    throw 'Expected the official Phira v0.8.3 Android shell.'
}
$xml = $xml.Replace('package="org.flos.phira"', 'package="org.phira.vulkan"').
    Replace('org.flos.phira.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION', 'org.phira.vulkan.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION').
    Replace('org.flos.phira.androidx-startup', 'org.phira.vulkan.androidx-startup').
    Replace('android:minSdkVersion="22"', 'android:minSdkVersion="24"').
    Replace('<application', '<uses-feature android:name="android.hardware.vulkan.version" android:version="0x00400000" android:required="true"/><application')
$xml = $xml -creplace '(android:label="[^"]*)Phira', '$1Phira Vulkan'

# apkanalyzer prints enum values and resource references numerically. Link
# against the unchanged resources.arsc of the pinned APK to keep the same IDs.
$xml = $xml.Replace('@ref/0x7f0f001c', 'Phira Vulkan').
    Replace('@ref/0x7f0d0000', '@*org.flos.phira:mipmap/icon').
    Replace('@ref/0x7f1002b8', '@*org.flos.phira:style/Theme.phira').
    Replace('@ref/0x7f1002b9', '@*org.flos.phira:style/Theme.phira.Player').
    Replace('protectionLevel="0x2"', 'protectionLevel="signature"').
    Replace('launchMode="3"', 'launchMode="singleInstance"').
    Replace('screenOrientation="6"', 'screenOrientation="sensorLandscape"').
    Replace('screenOrientation="0"', 'screenOrientation="landscape"').
    Replace('configChanges="0x5a0"', 'configChanges="keyboardHidden|orientation|screenLayout|screenSize"')

$work = [IO.Directory]::CreateDirectory((Join-Path $CacheDir ([IO.Path]::GetRandomFileName()))).FullName
try {
    $manifest = "$work/AndroidManifest.xml"
    $resources = "$work/manifest.apk"
    $unsigned = "$work/unsigned.apk"
    $aligned = "$work/aligned.apk"
    $signed = "$work/signed.apk"
    Set-Content -LiteralPath $manifest -Value $xml -Encoding utf8NoBOM
    Invoke-AndroidTool "$tools/aapt2.exe" @('link', '-I', "$platform/android.jar", '-I', $BaseApk, '--manifest', $manifest, '-o', $resources)

    $base = [IO.Compression.ZipFile]::OpenRead($BaseApk)
    $linked = [IO.Compression.ZipFile]::OpenRead($resources)
    $apk = [IO.Compression.ZipFile]::Open($unsigned, 'Create')
    try {
        if (!$base.GetEntry($nativeEntry)) { throw "Missing $nativeEntry in $BaseApk" }
        foreach ($item in $base.Entries) {
            $name = $item.FullName
            if ($name -match '^META-INF/(MANIFEST\.MF|[^/]+\.(SF|RSA|DSA|EC))$') { continue }
            $compression = if ($item.CompressedLength -eq $item.Length) { 'NoCompression' } else { 'Optimal' }
            $entry = $apk.CreateEntry($name, $compression)
            $entry.LastWriteTime = $item.LastWriteTime
            $source = switch ($name) {
                'AndroidManifest.xml' { $linked.GetEntry($name).Open() }
                $nativeEntry { [IO.File]::OpenRead($Library) }
                default { $item.Open() }
            }
            $target = $entry.Open()
            try { $source.CopyTo($target) }
            finally { $source.Dispose(); $target.Dispose() }
        }
    } finally {
        $apk.Dispose()
        $linked.Dispose()
        $base.Dispose()
    }

    Invoke-AndroidTool "$tools/zipalign.exe" @('-P', '16', '4', $unsigned, $aligned)
    if (!(Test-Path -LiteralPath $key)) {
        Invoke-AndroidTool $keytool @(
            '-genkeypair', '-storetype', 'PKCS12', '-keystore', $key, '-storepass', 'android',
            '-alias', 'phira-vulkan-debug', '-keyalg', 'RSA', '-keysize', '2048', '-validity', '10000',
            '-dname', 'CN=Phira Vulkan Local Debug'
        )
    }
    Invoke-AndroidTool $java @('-jar', $signer, 'sign', '--ks', $key, '--ks-pass', 'pass:android', '--v4-signing-enabled', 'false', '--out', $signed, $aligned)
    Invoke-AndroidTool $java @('-jar', $signer, 'verify', '--verbose', $signed)
    Invoke-AndroidTool "$tools/zipalign.exe" @('-c', '-P', '16', '4', $signed)
    $badging = Invoke-AndroidTool "$tools/aapt.exe" @('dump', 'badging', $signed)
    foreach ($expected in @("package: name='org.phira.vulkan'", "sdkVersion:'24'", "application-label:'Phira Vulkan'",
        "launchable-activity: name='org.flos.phira.MainActivity'", "native-code: 'arm64-v8a'", 'android.hardware.vulkan.version')) {
        if (!($badging -like "*$expected*")) { throw "APK validation failed, missing $expected" }
    }
    Copy-Item -LiteralPath $signed -Destination $Output -Force
    Write-Host "Phira Vulkan (arm64-v8a, local debug key): $Output"
} finally {
    foreach ($file in @($manifest, $resources, $unsigned, $aligned, $signed)) {
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file -Force }
    }
    [IO.Directory]::Delete($work)
}
