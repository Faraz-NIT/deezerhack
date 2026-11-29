param(
    [string]$InstanceType = 'r7i.xlarge',
    [string]$Profile = 'deezerchallenge',
    [string]$Region = 'eu-west-3',
    [string]$Account = $env:DEEZER_AWS_ACCOUNT_ID
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$stateDir = Join-Path $repo '.ec2'
$statePath = Join-Path $stateDir 'instance.json'
$accountPath = Join-Path $stateDir 'account-id'
if (-not $Account -and (Test-Path -LiteralPath $accountPath)) {
    $Account = (Get-Content -Raw -LiteralPath $accountPath).Trim()
}
if ($Account -notmatch '^\d{12}$') {
    throw 'Specify the expected 12-digit AWS account ID with -Account or DEEZER_AWS_ACCOUNT_ID.'
}

function Invoke-ProjectAws {
    $response = & aws.exe @args --profile $Profile --region $Region --no-cli-pager
    if ($LASTEXITCODE -ne 0) { throw "AWS CLI failed ($LASTEXITCODE)." }
    return $response
}

$actualAccount = Invoke-ProjectAws sts get-caller-identity --query Account --output text
if ($actualAccount -ne $Account) { throw "Unexpected AWS account $actualAccount." }
if (Test-Path -LiteralPath $statePath) {
    Get-Content -LiteralPath $statePath
    return
}

$subnets = Invoke-ProjectAws ec2 describe-subnets --filters 'Name=default-for-az,Values=true' 'Name=map-public-ip-on-launch,Values=true' --query 'sort_by(Subnets,&AvailabilityZone)[].[SubnetId,VpcId,AvailabilityZone]' --output json | ConvertFrom-Json
$zones = Invoke-ProjectAws ec2 describe-instance-type-offerings --location-type availability-zone --filters "Name=instance-type,Values=$InstanceType" --query 'InstanceTypeOfferings[].Location' --output json | ConvertFrom-Json
$subnet = $subnets | Where-Object { $_[2] -in $zones } | Select-Object -First 1
if (!$subnet) { throw "No public default subnet offers $InstanceType in $Region." }

$ami = Invoke-ProjectAws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text
$rootDevice = Invoke-ProjectAws ec2 describe-images --image-ids $ami --owners '099720109477' --query 'Images[0].RootDeviceName' --output text
if ($rootDevice -notlike '/dev/*') { throw 'Could not verify Canonical Ubuntu AMI.' }

New-Item -ItemType Directory -Path $stateDir -Force | Out-Null
$key = Join-Path $stateDir 'id_ed25519'
if (!(Test-Path -LiteralPath $key)) {
    if ($PSVersionTable.PSVersion.Major -lt 7) {
        & ssh-keygen.exe -q -t ed25519 -f $key -N '""' -C deezer-apc
    } else {
        & ssh-keygen.exe -q -t ed25519 -f $key -N '' -C deezer-apc
    }
    if ($LASTEXITCODE -ne 0) { throw 'SSH key generation failed.' }
}
$publicKey = "$key.pub"
$keyFingerprint = (Get-FileHash -LiteralPath $publicKey -Algorithm SHA256).Hash.Substring(0, 10).ToLower()
$keyName = "deezer-apc-$keyFingerprint"
$keyCount = Invoke-ProjectAws ec2 describe-key-pairs --filters "Name=key-name,Values=$keyName" --query 'length(KeyPairs)' --output text
if ($keyCount -eq '0') {
    Invoke-ProjectAws ec2 import-key-pair --key-name $keyName --public-key-material "fileb://$publicKey" --query KeyPairId --output text | Out-Null
}

$sourceIp = [string](& curl.exe -4 -fsS --max-time 10 https://checkip.amazonaws.com | Select-Object -First 1)
$sourceIp = $sourceIp.Trim()
if ($sourceIp -notmatch '^[0-9]{1,3}(\.[0-9]{1,3}){3}$') { throw "Unexpected response from the AWS IP address endpoint: '$sourceIp'." }
$cidr = "$sourceIp/32"
$sgName = "deezer-apc-$keyFingerprint"
$sg = Invoke-ProjectAws ec2 describe-security-groups --filters "Name=group-name,Values=$sgName" "Name=vpc-id,Values=$($subnet[1])" --query 'SecurityGroups[0].GroupId' --output text
if ($sg -eq 'None') {
    $sg = Invoke-ProjectAws ec2 create-security-group --group-name $sgName --description 'Deezer playlist continuation workstation' --vpc-id $subnet[1] --query GroupId --output text
}
$allowed = Invoke-ProjectAws ec2 describe-security-groups --group-ids $sg --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp' --output json | ConvertFrom-Json
if ($cidr -notin $allowed) {
    Invoke-ProjectAws ec2 authorize-security-group-ingress --group-id $sg --protocol tcp --port 22 --cidr $cidr --query Return --output text | Out-Null
}

$blocks = "DeviceName=$rootDevice,Ebs={VolumeSize=200,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}"
$instanceTags = 'ResourceType=instance,Tags=[{Key=Name,Value=deezer-apc},{Key=Project,Value=deezer-apc}]'
$volumeTags = 'ResourceType=volume,Tags=[{Key=Name,Value=deezer-apc-root},{Key=Project,Value=deezer-apc}]'
$launchArgs = @(
    'ec2', 'run-instances', '--image-id', $ami, '--instance-type', $InstanceType,
    '--subnet-id', $subnet[0], '--security-group-ids', $sg, '--associate-public-ip-address',
    '--key-name', $keyName, '--metadata-options', 'HttpTokens=required,HttpPutResponseHopLimit=1',
    '--block-device-mappings', $blocks, '--tag-specifications', $instanceTags, $volumeTags,
    '--client-token', "deezer-apc-$keyFingerprint-$InstanceType", '--count', '1',
    '--query', 'Instances[0].InstanceId', '--output', 'text'
)
$id = Invoke-ProjectAws @launchArgs
@{ instance_id = $id; profile = $Profile; region = $Region; security_group = $sg; key = 'id_ed25519' } |
    ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding ascii
Get-Content -LiteralPath $statePath
