# Dot-source in each development terminal: . .\backend\dev_postgres.ps1
# Dedicated loopback-only development cluster, independent of installed services.
param([string]$PgBin = 'C:\Program Files\PostgreSQL\16\bin', [int]$Port = 55432)
$pgRoot = Join-Path $env:LOCALAPPDATA 'IssuePilot\postgres-dev'
$pgData = Join-Path $pgRoot 'data'
$pgKey = Join-Path $pgRoot 'password'
if (!(Test-Path -LiteralPath (Join-Path $PgBin 'pg_ctl.exe'))) { throw "PostgreSQL tools unavailable: $PgBin" }
New-Item -ItemType Directory -Force -Path $pgRoot | Out-Null
if (!(Test-Path -LiteralPath (Join-Path $pgData 'PG_VERSION'))) {
    if (!(Test-Path -LiteralPath $pgKey)) {
        [IO.File]::WriteAllText($pgKey, [Guid]::NewGuid().ToString('N') + [Guid]::NewGuid().ToString('N'))
    }
    & (Join-Path $PgBin 'initdb.exe') -D $pgData -U issuepilot --auth=scram-sha-256 "--pwfile=$pgKey" --encoding=UTF8 --locale=C
    if ($LASTEXITCODE -ne 0) { throw 'initdb failed' }
}
& (Join-Path $PgBin 'pg_ctl.exe') -D $pgData status | Out-Null
if ($LASTEXITCODE -ne 0) {
    & (Join-Path $PgBin 'pg_ctl.exe') -D $pgData -l (Join-Path $pgRoot 'postgres.log') -o "-h 127.0.0.1 -p $Port" -w start
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL startup failed' }
}
$env:DATABASE_URL = 'postgresql://issuepilot:' + [IO.File]::ReadAllText($pgKey).Trim() + "@127.0.0.1:$Port/postgres"
