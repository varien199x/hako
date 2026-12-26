param(
    [string]$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk",
    [string]$JdkRoot = "$env:LOCALAPPDATA\Android\jdk17",
    [string]$BuildToolsVersion = "36.0.0",
    [string]$PlatformVersion = "android-36",
    [string]$KeystorePath = "$env:USERPROFILE\.hako-keys\hako-play-upload.jks",
    [string]$KeyAlias = "hako-upload",
    [string]$KeyPass = ""
)

$ErrorActionPreference = "Stop"

$AppDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoDir  = Split-Path -Parent $AppDir
$BuildDir = Join-Path $AppDir "build-aab"
$DistDir  = Join-Path $AppDir "dist"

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
$JavaBin   = Split-Path -Parent $Javac
$JavaExe   = Join-Path $JavaBin "java.exe"
$Keytool   = Join-Path $JavaBin "keytool.exe"
$Jarsigner = Join-Path $JavaBin "jarsigner.exe"
$env:JAVA_HOME = Split-Path -Parent $JavaBin
$env:PATH = "$JavaBin;$env:PATH"

$BuildTools = Join-Path $SdkRoot "build-tools\$BuildToolsVersion"
$AndroidJar = Join-Path $SdkRoot "platforms\$PlatformVersion\android.jar"
$Aapt2      = Join-Path $BuildTools "aapt2.exe"
$D8         = Join-Path $BuildTools "d8.bat"
$Bundletool = (Get-ChildItem (Join-Path $SdkRoot "bundletool") -Filter "bundletool-all-*.jar" | Select-Object -First 1).FullName

$SoArm64 = Join-Path $RepoDir "target-android\aarch64-linux-android\release\libpocket_ffi.so"
$SoX64   = Join-Path $RepoDir "target-android\x86_64-linux-android\release\libpocket_ffi.so"

foreach ($req in @($AndroidJar, $Aapt2, $D8, $Bundletool, $SoArm64, $SoX64)) {
    if (-not (Test-Path $req)) { throw "Missing required file: $req" }
}

# Ensure persistent Play Upload Keystore exists OUTSIDE the git repo
$KeyDir = Split-Path -Parent $KeystorePath
$PassFile = Join-Path $KeyDir "upload-keystore-password.txt"
if ([string]::IsNullOrWhiteSpace($KeyPass)) {
    if (Test-Path $PassFile) {
        $KeyPass = (Get-Content $PassFile -Raw).Trim()
    } else {
        New-Item -ItemType Directory -Force $KeyDir | Out-Null
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        $bytes = New-Object byte[] 24
        $rng.GetBytes($bytes)
        $KeyPass = [Convert]::ToBase64String($bytes).Replace('+','A').Replace('/','B').Replace('=','')
        Set-Content -Path $PassFile -Value $KeyPass -NoNewline
        Write-Host "Generated new Play Upload Keystore password at $PassFile (BACK THIS UP SECURELY!)"
    }
}
if (-not (Test-Path $KeystorePath)) {
    New-Item -ItemType Directory -Force $KeyDir | Out-Null
    Write-Host "Generating RSA-4096 Google Play Upload Keystore at $KeystorePath..."
    & $Keytool -genkeypair -v -keystore $KeystorePath -storetype PKCS12 `
        -storepass $KeyPass -alias $KeyAlias -keypass $KeyPass `
        -keyalg RSA -keysize 4096 -validity 10000 `
        -dname "CN=Hako,OU=Engineering,O=Varien,C=US"
    if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}

Remove-Item -Recurse -Force $BuildDir -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$BuildDir\classes", "$BuildDir\dex", $DistDir | Out-Null

Write-Host "[1/6] Compiling Java sources against $PlatformVersion..."
$JavaFiles = Get-ChildItem (Join-Path $AppDir "src") -Recurse -Filter "*.java" | ForEach-Object { $_.FullName }
& $Javac -encoding UTF-8 --release 11 -classpath $AndroidJar -d "$BuildDir\classes" @JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

Write-Host "[2/6] Converting bytecode to release DEX via d8..."
$ClassFiles = Get-ChildItem "$BuildDir\classes" -Recurse -Filter "*.class" | ForEach-Object { $_.FullName }
& $D8 --release --min-api 28 --lib $AndroidJar --output "$BuildDir\dex" @ClassFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "[3/6] Compiling & linking proto-format resources for io.varien.hako (API 36, non-debuggable)..."
$ResZip   = Join-Path $BuildDir "res.zip"
$ProtoApk = Join-Path $BuildDir "base-proto.apk"
& $Aapt2 compile --dir (Join-Path $AppDir "res") -o $ResZip
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }
& $Aapt2 link --proto-format -o $ProtoApk -I $AndroidJar `
    --manifest (Join-Path $AppDir "AndroidManifest.release.xml") `
    --min-sdk-version 28 --target-sdk-version 36 `
    -A (Join-Path $AppDir "assets") $ResZip
if ($LASTEXITCODE -ne 0) { throw "aapt2 link --proto-format failed" }

Write-Host "[4/6] Assembling Android App Bundle base module (base.zip)..."
$BaseZip = Join-Path $BuildDir "base.zip"
$DexFile = Join-Path $BuildDir "dex\classes.dex"
@"
import zipfile, os
proto = r'$ProtoApk'
out   = r'$BaseZip'
dex   = r'$DexFile'
so64  = r'$SoArm64'
sox64 = r'$SoX64'
with zipfile.ZipFile(proto, 'r') as zin, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == 'AndroidManifest.xml':
            zout.writestr('manifest/AndroidManifest.xml', data)
        else:
            zout.writestr(item.filename, data)
    zout.write(dex, 'dex/classes.dex', compress_type=zipfile.ZIP_DEFLATED)
    zout.write(so64, 'lib/arm64-v8a/libpocket_ffi.so', compress_type=zipfile.ZIP_DEFLATED)
    zout.write(sox64, 'lib/x86_64/libpocket_ffi.so', compress_type=zipfile.ZIP_DEFLATED)
"@ | python -
if ($LASTEXITCODE -ne 0) { throw "base.zip assembly failed" }

Write-Host "[5/6] Building hako-release.aab with bundletool..."
$FinalAab = Join-Path $DistDir "hako-release.aab"
Remove-Item $FinalAab -Force -ErrorAction SilentlyContinue
# BundleConfig.json ensures uncompressedNativeLibs + 16KB page alignment in Play-generated APKs
$BundleCfg = Join-Path $BuildDir "BundleConfig.json"
@'
{
  "optimizations": {
    "uncompressNativeLibraries": { "enabled": true },
    "uncompressDexFiles": { "enabled": true },
    "splitsConfig": {
      "splitDimension": [
        { "value": "ABI", "negate": false },
        { "value": "SCREEN_DENSITY", "negate": false },
        { "value": "LANGUAGE", "negate": false }
      ]
    }
  }
}
'@ | Set-Content -Path $BundleCfg -Encoding UTF8

& $JavaExe -jar $Bundletool build-bundle --modules="$BaseZip" --output="$FinalAab" --config="$BundleCfg"
if ($LASTEXITCODE -ne 0) { throw "bundletool build-bundle failed" }

Write-Host "[6/6] Signing & validating $FinalAab..."
& $Jarsigner -verbose -sigalg SHA256withRSA -digestalg SHA-256 `
    -keystore $KeystorePath -storepass $KeyPass -keypass $KeyPass `
    $FinalAab $KeyAlias | Out-Null
if ($LASTEXITCODE -ne 0) { throw "jarsigner failed" }

& $JavaExe -jar $Bundletool validate --bundle="$FinalAab"
if ($LASTEXITCODE -ne 0) { throw "bundletool validate failed" }

$SizeMb = [Math]::Round((Get-Item $FinalAab).Length / 1MB, 2)
Write-Host "SUCCESS: Built & validated Play Store bundle $FinalAab ($SizeMb MB)"
Write-Host "Upload Keystore: $KeystorePath (keep backed up — never commit!)"
