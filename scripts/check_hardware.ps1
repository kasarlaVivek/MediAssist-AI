# Run from PowerShell; read-only hardware inspection. No admin required.
Write-Output "CPU"
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
Write-Output "RAM (GiB)"
$ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
[math]::Round($ram / 1GB, 2)
Write-Output "GPU"
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Write-Output "NVIDIA details (if available)"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} else {
    Write-Output "nvidia-smi not found; CUDA availability will be checked in Phase 1/2."
}
Write-Output "Drive free space (GiB)"
Get-PSDrive -PSProvider FileSystem | Select-Object Name, @{Name="FreeGiB";Expression={[math]::Round($_.Free / 1GB, 1)}}
