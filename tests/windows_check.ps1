# Danu on a Windows PC (Intel Arc, AMD, NVIDIA): build with MSYS2/MinGW, list the
# OpenCL devices, run the back-end checks and a short benchmark, and leave one
# report. Run from PowerShell (no administrator rights needed unless MSYS2 has
# to be installed):
#   powershell -ExecutionPolicy Bypass -File windows_check.ps1
#   $env:BRANCH = 'main'; $env:SKIP_BENCH = '1'     (optional, before running)
# The build has no NetCDF (the NetCDF rain case is left out). Needs the GPU
# driver's OpenCL runtime (the normal graphics driver installs it).
$ErrorActionPreference = 'Continue'
$Branch = if ($env:BRANCH) { $env:BRANCH } else { 'main' }
$Repo = 'nickdbendickson/danu'
$Here = Join-Path $HOME 'DamSuite\kit'
New-Item -ItemType Directory -Force -Path $Here | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$Log = Join-Path $Here "danu-windows-run-$Stamp.log"
$Report = Join-Path $Here "danu-windows-report-$Stamp.txt"
Start-Transcript -Path $Log | Out-Null

function Say($m) { Write-Host "`n== $m" }
function Stop-Here($m) { Write-Host "`nSTOPPED: $m"; Stop-Transcript | Out-Null; exit 1 }

Say "Danu Windows test $Stamp on $([Environment]::OSVersion.VersionString)"
Get-CimInstance Win32_VideoController | ForEach-Object { Write-Host ("GPU: {0}, driver {1}" -f $_.Name, $_.DriverVersion) }
Write-Host ("CPU: {0}" -f (Get-CimInstance Win32_Processor | Select-Object -First 1).Name)

Say "MSYS2"
$Msys = 'C:\msys64'
if (-not (Test-Path "$Msys\usr\bin\bash.exe")) {
  $inst = Join-Path $Here 'msys2-installer.exe'
  Write-Host "installing MSYS2 into $Msys (about 100 MB)"
  Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/msys2/msys2-installer/releases/latest/download/msys2-x86_64-latest.exe' -OutFile $inst
  & $inst in --confirm-command --accept-messages --root $Msys
  if (-not (Test-Path "$Msys\usr\bin\bash.exe")) { Stop-Here "MSYS2 did not install; install it from https://www.msys2.org and run this again" }
}

# the work, as a bash script run inside the MINGW64 environment
$Work = (Join-Path $Here "windows_work_$Stamp") -replace '\\','/'
$HereU = $Here -replace '\\','/'
$bash = @"
set -u
export MSYSTEM=MINGW64
export PATH=/mingw64/bin:/usr/bin:`$PATH
cd '$HereU' || exit 1
echo '== packages'
pacman -Sy --noconfirm --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-cmake mingw-w64-x86_64-ninja \
  mingw-w64-x86_64-libgomp mingw-w64-x86_64-opencl-headers mingw-w64-x86_64-opencl-icd \
  mingw-w64-x86_64-python diffutils tar gzip unzip 2>&1 | tail -3
echo '== source: $Repo ($Branch)'
mkdir -p '$Work' && cd '$Work' || exit 1
curl -fsL -o src.tgz 'https://github.com/$Repo/archive/refs/heads/$Branch.tar.gz' || { echo 'branch not found: main'; curl -fsL -o src.tgz 'https://github.com/$Repo/archive/refs/heads/main.tar.gz'; }
tar xzf src.tgz && cd danu-*/ || { echo 'STOPPED: no source'; exit 1; }
sed 's/set(_NETCDF 1)/set(_NETCDF 0)/' config.float.cmake > config.win.cmake
echo '== build'
cmake -S source -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -D_CONFIG="`$PWD/config.win.cmake" > cmake.log 2>&1 || { tail -20 cmake.log; echo 'STOPPED: cmake failed'; exit 1; }
cmake --build build --target lisflood generateDG2DEM generateDG2start > build.log 2>&1 || { grep -E 'error|Error' build.log | head -20; echo 'STOPPED: build failed'; exit 1; }
./build/lisflood -version | head -3
echo '== devices'
./build/lisflood -devices
echo '== check_backends.sh'
DANU_NO_NETCDF=1 WORK="`$PWD/check_work" tests/check_backends.sh build/lisflood
rc=`$?
# 2 means there is no OpenCL device Danu can use (the driver's OpenCL runtime is
# missing, or the device's divide and sqrt are not CPU-exact): the device checks
# could not run, which is neither a pass nor a failure
case `$rc in
0) echo 'check_backends: PASSED (exit status 0)';;
2) echo 'check_backends: SKIPPED (exit status 2: no OpenCL device Danu can use)';;
*) echo "check_backends: FAILED (exit status `$rc)";;
esac
if [ -z "${env:SKIP_BENCH}" ]; then
  echo '== benchmark'
  python3 tests/bench.py build/lisflood --cases T01,T05 --configs fv1:cpu,fv1:opencl,fv2:devcpu,fv2:opencl,dg2:cpu,dg2:opencl,acc:cpu,acc:opencl --repeat 2 --work "`$PWD/bench_work" --md bench.md
fi
cp -r check_work/../check_work.log . 2>/dev/null
"@
$bashFile = Join-Path $Here "windows_run_$Stamp.sh"
[IO.File]::WriteAllText($bashFile, ($bash -replace "`r`n","`n"))
if ($env:SKIP_BENCH) { $env:SKIP_BENCH = '1' }
Say "build and tests (this takes a while; the first MSYS2 update can take several minutes)"
& "$Msys\usr\bin\bash.exe" -lc "bash '$($bashFile -replace '\\','/')'" 2>&1 | Tee-Object -FilePath (Join-Path $Here "danu-windows-output-$Stamp.txt")

Say "report"
$Out = Get-Content (Join-Path $Here "danu-windows-output-$Stamp.txt") -Raw
@(
  "Danu Windows test $Stamp; branch $Branch",
  ("machine: {0}; {1}" -f [Environment]::OSVersion.VersionString, ((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)),
  ((Get-CimInstance Win32_VideoController | ForEach-Object { "GPU: $($_.Name), driver $($_.DriverVersion)" }) -join "`n"),
  "build: MinGW, single precision, no NetCDF",
  "",
  $Out
) | Set-Content -Encoding UTF8 $Report
try { Get-Content $Report -Raw | Set-Clipboard; Write-Host "(the report is also on your clipboard)" } catch {}
Write-Host "`nREPORT: $Report"
Write-Host "Send that file back (or paste the clipboard)."
Stop-Transcript | Out-Null
