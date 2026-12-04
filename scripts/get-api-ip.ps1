param([string]$Region = "ap-southeast-2")
$task = aws ecs list-tasks --cluster fraudshield --service-name fraudshield-api --desired-status RUNNING --region $Region --query "taskArns[0]" --output text
if (-not $task -or $task -eq "None") { Write-Error "No running task yet. Wait a minute and retry."; exit 1 }
$eni = aws ecs describe-tasks --cluster fraudshield --tasks $task --region $Region --query "tasks[0].attachments[0].details[?name=='networkInterfaceId'].value | [0]" --output text
aws ec2 describe-network-interfaces --network-interface-ids $eni --region $Region --query "NetworkInterfaces[0].Association.PublicIp" --output text