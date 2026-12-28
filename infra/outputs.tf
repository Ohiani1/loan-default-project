output "url" {
  value = aws_apigatewayv2_api.main.api_endpoint
}

output "image_repository" {
  value = aws_ecr_repository.api.repository_url
}

output "prediction_logs" {
  value = "s3://${aws_s3_bucket.predictions.bucket}"
}

output "task_definition" {
  value = aws_ecs_task_definition.api.arn
}
