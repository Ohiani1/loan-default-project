# Plans the whole stack against a fake AWS, so CI checks it without an account.
mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = { names = ["us-east-1a", "us-east-1b"] }
  }
  mock_data "aws_caller_identity" {
    defaults = { account_id = "123456789012" }
  }
  mock_data "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::123456789012:role/loan-default" }
  }
  mock_resource "aws_ssm_parameter" {
    defaults = { arn = "arn:aws:ssm:us-east-1:123456789012:parameter/loan-default/api-key" }
  }
  mock_resource "aws_ecr_repository" {
    defaults = { repository_url = "123456789012.dkr.ecr.us-east-1.amazonaws.com/loan-default-api" }
  }
  mock_resource "aws_service_discovery_service" {
    defaults = { arn = "arn:aws:servicediscovery:us-east-1:123456789012:service/srv-1" }
  }
  mock_resource "aws_ecs_task_definition" {
    defaults = { arn = "arn:aws:ecs:us-east-1:123456789012:task-definition/loan-default-api:1" }
  }
}

variables {
  image_tag = "abc123"
}

run "stack" {
  command = apply # against the fake provider: nothing is created

  assert {
    condition     = !anytrue([for r in keys(aws_apigatewayv2_route.api) : strcontains(r, "metrics")])
    error_message = "/metrics must not be public."
  }
  assert {
    condition     = aws_vpc_security_group_ingress_rule.api_from_gateway.cidr_ipv4 == null
    error_message = "Only API Gateway may connect to the containers."
  }
  assert {
    condition = endswith(
    jsondecode(aws_ecs_task_definition.api.container_definitions)[0].image, "loan-default-api:abc123")
    error_message = "The container must run the requested image."
  }
  assert {
    condition = [
      for s in jsondecode(aws_ecs_task_definition.api.container_definitions)[0].secrets : s.name
    ] == ["API_KEY"]
    error_message = "The API must get its key, or it would be open to everyone."
  }
  # bootstrap.yaml lets the container write only to a bucket with this name.
  assert {
    condition     = aws_s3_bucket.predictions.bucket == "loan-default-predictions-123456789012"
    error_message = "The bucket name must match the one in bootstrap.yaml."
  }
}
