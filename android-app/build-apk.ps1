param(
    [string]$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$JdkRoot = "$env:LOCALAPPDATA\Android\jdk17",
    [string]$BuildToolsVersion = "36.0.0",
    [string]$PlatformVersion = "android-36"
)

$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoDir = Split-Path -Parent $AppDir
$BuildDir = Join-Path $AppDir "build"
$DistDir = Join-Path $AppDir "dist"

$Javac = $null
if (Test-Path $JdkRoot) {
    $Javac = (Get-ChildItem $JdkRoot -Recurse -Filter "javac.exe" -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
}
if (-not $Javac) {
    $cmd = Get-Command javac.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Javac = $cmd.Source }
}
if (-not $Javac -and $env:JAVA_HOME -and (Test-Path "$env:JAVA_HOME\bin\javac.exe")) {
    $Javac = "$env:JAVA_HOME\bin\javac.exe"
}
if (-not $Javac) { throw "Could not locate javac.exe — pass -JdkRoot or add JDK 17+ to PATH." }
$JavaBin = Split-Path -Parent $Javac
$Keytool = Join-Path $JavaBin "keytool.exe"
$env:JAVA_HOME = Split-Path -Parent $JavaBin
$env:PATH = "$JavaBin;$env:PATH"

$BuildTools = Join-Path $SdkRoot "build-tools\$BuildToolsVersion"
$AndroidJar = Join-Path $SdkRoot "platforms\$PlatformVersion\android.jar"
$Aapt2 = Join-Path $BuildTools "aapt2.exe"
$D8 = Join-Path $BuildTools "d8.bat"
$ZipAlign = Join-Path $BuildTools "zipalign.exe"
$ApkSigner = Join-Path $BuildTools "apksigner.bat"

$SoArm64 = Join-Path $RepoDir "target-android\aarch64-linux-android\release\libpocket_ffi.so"
$SoX64   = Join-Path $RepoDir "target-android\x86_64-linux-android\release\libpocket_ffi.so"

if (-not (Test-Path $SoArm64)) { throw "Missing $SoArm64" }
if (-not (Test-Path $SoX64))   { throw "Missing $SoX64" }

Remove-Item -Recurse -Force $BuildDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$BuildDir\classes", "$BuildDir\dex", "$BuildDir\apk-stage\lib\arm64-v8a", "$BuildDir\apk-stage\lib\x86_64", $DistDir | Out-Null

Write-Host "[1/6] Compiling Java sources against $PlatformVersion..."
$JavaFiles = Get-ChildItem (Join-Path $AppDir "src") -Recurse -Filter "*.java" | ForEach-Object { $_.FullName }
& $Javac -encoding UTF-8 --release 11 -classpath $AndroidJar -d "$BuildDir\classes" @JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

Write-Host "[2/6] Converting bytecode to DEX via d8..."
$ClassFiles = Get-ChildItem "$BuildDir\classes" -Recurse -Filter "*.class" | ForEach-Object { $_.FullName }
& $D8 --min-api 28 --lib $AndroidJar --output "$BuildDir\dex" @ClassFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "[3/6] Compiling resources & linking AndroidManifest.xml with aapt2..."
$BaseApk = Join-Path $BuildDir "base.apk"
$ResDir = Join-Path $AppDir "res"
$AssetsDir = Join-Path $AppDir "assets"
$ResZip = Join-Path $BuildDir "res.zip"
$AaptArgs = @("link", "-o", $BaseApk, "-I", $AndroidJar, "--manifest", (Join-Path $AppDir "AndroidManifest.xml"), "--min-sdk-version", "28", "--target-sdk-version", "35")
if (Test-Path $ResDir) {
    & $Aapt2 compile --dir $ResDir -o $ResZip
    if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }
    $AaptArgs += $ResZip
}
if (Test-Path $AssetsDir) {
    $AaptArgs += @("-A", $AssetsDir)
}
& $Aapt2 @AaptArgs
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "[4/6] Packaging classes.dex + arm64-v8a & x86_64 Rust native libraries (store-uncompressed for mmap)..."
Copy-Item "$BuildDir\dex\classes.dex" "$BuildDir\apk-stage\classes.dex"
Copy-Item $SoArm64 "$BuildDir\apk-stage\lib\arm64-v8a\libpocket_ffi.so"
Copy-Item $SoX64   "$BuildDir\apk-stage\lib\x86_64\libpocket_ffi.so"

$UnsignedApk = Join-Path $BuildDir "unsigned.apk"
python -c @"
import zipfile, os
base = r'$BaseApk'
out = r'$UnsignedApk'
stage = r'$BuildDir\apk-stage'
with zipfile.ZipFile(base, 'r') as zin, zipfile.ZipFile(out, 'w') as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        zout.writestr(item, data)
    # Add classes.dex compressed
    zout.write(os.path.join(stage, 'classes.dex'), 'classes.dex', compress_type=zipfile.ZIP_DEFLATED)
    # Add .so UNCOMPRESSED (ZIP_STORED) for Android extractNativeLibs=false direct mmap!
    for abi in ('arm64-v8a', 'x86_64'):
        src = os.path.join(stage, 'lib', abi, 'libpocket_ffi.so')
        zout.write(src, f'lib/{abi}/libpocket_ffi.so', compress_type=zipfile.ZIP_STORED)
"@
if ($LASTEXITCODE -ne 0) { throw "APK zip packaging failed" }

Write-Host "[5/6] Page-aligning APK (16KB for Android 15/16) via zipalign..."
$AlignedApk = Join-Path $BuildDir "aligned.apk"
& $ZipAlign -P 16 -f 4 $UnsignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

Write-Host "[6/6] Signing APK with debug keystore..."
$Keystore = Join-Path $AppDir "debug.keystore"
if (-not (Test-Path $Keystore)) {
    & $Keytool -genkeypair -v -keystore $Keystore -storepass pocketrs -alias pocketrs -keypass pocketrs -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hako,O=Hako,C=US" | Out-Null
}
$FinalApk = Join-Path $DistDir "hako.apk"
& $ApkSigner sign --ks $Keystore --ks-pass pass:pocketrs --key-pass pass:pocketrs --out $FinalApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }
Remove-Item "$FinalApk.idsig" -Force -ErrorAction SilentlyContinue

$SizeMb = [Math]::Round((Get-Item $FinalApk).Length / 1MB, 2)
Write-Host "SUCCESS: Built $FinalApk ($SizeMb MB)"
