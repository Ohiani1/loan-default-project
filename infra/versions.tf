terraform {
  required_version = ">= 1.11" # write-only arguments and S3 state locking

  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.75" }
    random = { source = "hashicorp/random", version = "~> 3.7" }
  }

  # The bucket comes from bootstrap.yaml; the workflow passes its name and region.
  backend "s3" {
    key          = "loan-default/terraform.tfstate"
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = { project = local.name } }
}

data "aws_caller_identity" "current" {}

locals {
  name       = "loan-default"
  port       = 8000
  account_id = data.aws_caller_identity.current.account_id
}
