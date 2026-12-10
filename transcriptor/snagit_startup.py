from base64 import b64encode
import os
from pathlib import Path
import subprocess
import sys
import time


TASK_NAME = 'Video Transcriptor - Snagit'
ROOT = Path(__file__).resolve().parents[1]


def quote_powershell(value):
    return "'" + str(value).replace("'", "''") + "'"


def setup_startup(folder, language, *, remove=False):
    if sys.platform != 'win32':
        raise RuntimeError('Snagit startup automation is available only on Windows')
    environment = os.environ.copy()
    environment['SNAGIT_TASK_NAME'] = TASK_NAME
    if remove:
        script = '''
        $task = Get-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -ErrorAction SilentlyContinue
        if ($task) {
            Stop-ScheduledTask -InputObject $task
            Unregister-ScheduledTask -InputObject $task -Confirm:$false
        }
        '''
    else:
        if not folder.is_dir():
            raise RuntimeError(f'Snagit folder not found: {folder}')
        log = Path(environment['LOCALAPPDATA']) / 'VideoTranscriptor' / 'snagit-watcher.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        worker = f'''$env:SNAGIT_TITLE_MODEL = $null
        & {quote_powershell(sys.executable)} -u -m transcriptor.watch_snagit --watch `
          --folder {quote_powershell(folder.resolve())} --language {quote_powershell(language)} `
          --since-ns {time.time_ns()} >> {quote_powershell(log)} 2>&1
        exit $LASTEXITCODE
        '''
        environment['SNAGIT_TASK_COMMAND'] = b64encode(worker.encode('utf-16-le')).decode('ascii')
        environment['SNAGIT_TASK_ROOT'] = str(ROOT)
        script = '''
        $task = Get-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -ErrorAction SilentlyContinue
        if (-not $task) {
            $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
            $action = New-ScheduledTaskAction -Execute (Join-Path $PSHOME 'powershell.exe') `
                -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand $env:SNAGIT_TASK_COMMAND" `
                -WorkingDirectory $env:SNAGIT_TASK_ROOT
            $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
            $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
            $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
                -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
            Register-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME -Action $action -Trigger $trigger `
                -Principal $principal -Settings $settings | Out-Null
        }
        Start-ScheduledTask -TaskName $env:SNAGIT_TASK_NAME
        '''
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                    "$ErrorActionPreference = 'Stop'; " + script], env=environment, check=True)
    if remove:
        print(f'Removed startup task: {TASK_NAME}')
    else:
        print(f'Startup task enabled: {TASK_NAME}\nLog: {log}')