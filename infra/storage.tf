resource "aws_ecr_repository" "api" {
  name                 = "${local.name}-api"
  image_tag_mutability = "IMMUTABLE" # a tag always means the same code and model
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last 10 images to roll back to"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_s3_bucket" "predictions" {
  bucket = "${local.name}-predictions-${local.account_id}"
  # The teardown workflow asks for confirmation first, then deletes the logs too.
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "predictions" {
  bucket                  = aws_s3_bucket.predictions.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "predictions" {
  bucket = aws_s3_bucket.predictions.id
  rule {
    id     = "expire"
    status = "Enabled"
    filter {}
    expiration { days = var.log_retention_days }
  }
}

# Ephemeral and write-only: the key goes to Parameter Store and never into Terraform's state.
ephemeral "random_password" "api_key" {
  length  = 40
  special = false
}

resource "aws_ssm_parameter" "api_key" {
  name             = "/${local.name}/api-key"
  type             = "SecureString"
  value_wo         = ephemeral.random_password.api_key.result
  value_wo_version = var.api_key_version
}
