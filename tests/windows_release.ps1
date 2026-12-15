# Build Danu's Windows release package on this PC (what the danu-release
# workflow's Windows job does on GitHub), test that it starts with nothing but
# Windows on the path, and attach it to the GitHub release if the GitHub CLI is
# installed and signed in.
#   powershell -ExecutionPolicy Bypass -File windows_release.ps1 [-Tag v0.1.1] [-NoUpload]
# Needs the Windows OpenCL runtime of the graphics driver at run time (the
# normal driver installs it). The build has no NetCDF, so no dynamic rain.
param([string]$Tag = 'v0.1.1', [switch]$NoUpload)
$ErrorActionPreference = 'Continue'
$Repo = 'nickdbendickson/danu'
$Here = Join-Path $HOME 'DamSuite\kit'
New-Item -ItemType Directory -Force -Path $Here | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
Start-Transcript -Path (Join-Path $Here "danu-windows-release-$Stamp.log") | Out-Null
function Stop-Here($m) { Write-Host "`nSTOPPED: $m"; Stop-Transcript | Out-Null; exit 1 }

Write-Host "== Danu Windows release $Tag"
$Msys = 'C:\msys64'
if (-not (Test-Path "$Msys\usr\bin\bash.exe")) {
  $inst = Join-Path $Here 'msys2-installer.exe'
  Write-Host "installing MSYS2 into $Msys (about 100 MB)"
  Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/msys2/msys2-installer/releases/latest/download/msys2-x86_64-latest.exe' -OutFile $inst
  & $inst in --confirm-command --accept-messages --root $Msys
  if (-not (Test-Path "$Msys\usr\bin\bash.exe")) { Stop-Here "MSYS2 did not install; install it from https://www.msys2.org and run this again" }
}

$Work = (Join-Path $Here "windows_release_$Stamp") -replace '\\','/'
$Pkg = "danu-$Tag-windows-x86_64"
$bash = @"
set -u
export MSYSTEM=MINGW64
export PATH=/mingw64/bin:/usr/bin:`$PATH
echo '== packages'
pacman -Sy --noconfirm --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-cmake mingw-w64-x86_64-ninja \
  mingw-w64-x86_64-libgomp mingw-w64-x86_64-opencl-headers mingw-w64-x86_64-opencl-icd zip tar gzip 2>&1 | tail -3
mkdir -p '$Work' && cd '$Work' || exit 1
echo '== source: $Repo $Tag'
curl -fsL -o src.tgz 'https://github.com/$Repo/archive/refs/tags/$Tag.tar.gz' || { echo 'STOPPED: no such tag'; exit 1; }
tar xzf src.tgz && cd danu-*/ || { echo 'STOPPED: no source'; exit 1; }
sed 's/set(_NETCDF 1)/set(_NETCDF 0)/' config.float.cmake > config.win.cmake
echo '== build'
cmake -S source -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -D_CONFIG="`$PWD/config.win.cmake" > cmake.log 2>&1 || { tail -20 cmake.log; echo 'STOPPED: cmake failed'; exit 1; }
cmake --build build --target lisflood generateDG2DEM generateDG2start > build.log 2>&1 || { grep -E 'error|Error' build.log | head -20; echo 'STOPPED: build failed'; exit 1; }
mkdir '$Pkg' && cp build/lisflood.exe build/generateDG2DEM.exe build/generateDG2start.exe LICENSE FORK.md README.md '$Pkg'/
# every MinGW DLL the programs need, found by the dynamic linker
for exe in lisflood generateDG2DEM generateDG2start; do
  ldd build/`$exe.exe | awk '/\/mingw64\// {print `$3}' | while read d; do cp -n "`$d" '$Pkg'/; done
done
ls '$Pkg'/*.dll > /dev/null 2>&1 || { echo 'STOPPED: ldd found no MinGW DLLs to ship'; exit 1; }
rm -f '$Pkg.zip'; zip -qr '$Pkg.zip' '$Pkg' || { echo 'STOPPED: zip failed'; exit 1; }
echo "PACKAGE: `$PWD/$Pkg.zip"
"@
$bashFile = Join-Path $Here "windows_release_$Stamp.sh"
[IO.File]::WriteAllText($bashFile, ($bash -replace "`r`n","`n"))
Write-Host "`n== build (the first MSYS2 update can take several minutes)"
$out = & "$Msys\usr\bin\bash.exe" -lc "bash '$($bashFile -replace '\\','/')'" 2>&1 | Tee-Object -Variable lines
$pkgLine = ($lines | Where-Object { $_ -match '^PACKAGE: ' } | Select-Object -Last 1)
if (-not $pkgLine) { Stop-Here "the build did not produce a package (see the output above)" }
$zipUnix = $pkgLine -replace '^PACKAGE: ',''
$Zip = (& "$Msys\usr\bin\cygpath.exe" -w $zipUnix).Trim()
$Dest = Join-Path $Here (Split-Path $Zip -Leaf)
if (-not (Test-Path $Zip)) { Stop-Here "the build reported $Zip but it is not there" }
Copy-Item -Force $Zip $Dest -ErrorAction Stop
# same form as sha256sum, which the release workflow publishes next to the zip
$Sum = "$Dest.sha256"
$hash = (Get-FileHash -Algorithm SHA256 $Dest).Hash.ToLower()
[IO.File]::WriteAllText($Sum, "$hash  $(Split-Path $Dest -Leaf)`n")
Write-Host "`npackage: $Dest ($([math]::Round((Get-Item $Dest).Length/1MB,1)) MB)"

Write-Host "`n== test: unpack and start it with only Windows on the path"
$T = Join-Path $Here "windows_release_test_$Stamp"
Expand-Archive -Force $Dest $T
$d = Join-Path $T $Pkg
$KeepPath = $env:PATH
$env:PATH = "$d;$env:SystemRoot\System32;$env:SystemRoot"
# collect all the output first: cutting the pipeline short with Select-Object
# can leave $LASTEXITCODE unset or -1 instead of the program's own exit code
$verOut = & (Join-Path $d 'lisflood.exe') -version 2>&1
$verExit = $LASTEXITCODE
$verOut | Select-Object -First 3
$devOut = & (Join-Path $d 'lisflood.exe') -devices 2>&1
$devOut | Select-Object -First 25
$env:PATH = $KeepPath   # the upload step needs gh, which lives outside System32
if ($null -eq $verExit -or $verExit -ne 0) { Stop-Here "lisflood.exe -version exited with $verExit on a clean Windows PATH (a shipped DLL is probably missing); not uploading a broken build" }

if (-not $NoUpload) {
  Write-Host "`n== attach to the GitHub release $Tag"
  if (Get-Command gh -ErrorAction SilentlyContinue) {
    gh auth status 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
      # replace the checksum too, so the release never lists a hash of an older zip
      gh release upload $Tag $Dest $Sum --clobber --repo $Repo
      if ($LASTEXITCODE -ne 0) { Stop-Here "gh release upload failed (exit $LASTEXITCODE); the release $Tag was not updated" }
    }
    else { Write-Host "gh is not signed in: run  gh auth login  and then  gh release upload $Tag `"$Dest`" `"$Sum`" --clobber --repo $Repo" }
  } else {
    Write-Host "the GitHub CLI is not installed. Attach the file by hand: github.com/$Repo/releases/tag/$Tag, Edit, drag $Dest and $Sum into the box, Update release."
  }
}
Write-Host "`nDONE: $Dest"
Stop-Transcript | Out-Null
