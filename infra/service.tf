resource "aws_cloudwatch_log_group" "api" {
  name              = "/${local.name}/api"
  retention_in_days = 14
}

resource "aws_ecs_cluster" "main" {
  name = local.name
}

resource "aws_ecs_cluster_capacity_providers" "main" {
  cluster_name       = aws_ecs_cluster.main.name
  capacity_providers = ["FARGATE", "FARGATE_SPOT"]
}

# Made by bootstrap.yaml, so that deploying doesn't need permission to create roles.
data "aws_iam_role" "execution" { name = "${local.name}-execution" }
data "aws_iam_role" "task" { name = "${local.name}-task" }

resource "aws_ecs_task_definition" "api" {
  family                   = "${local.name}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.cpu
  memory                   = var.memory
  execution_role_arn       = data.aws_iam_role.execution.arn
  task_role_arn            = data.aws_iam_role.task.arn
  skip_destroy             = true # keep earlier revisions for ECS to roll back to

  container_definitions = jsonencode([{
    name         = "api"
    image        = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
    essential    = true
    portMappings = [{ containerPort = local.port, protocol = "tcp" }]
    environment = [
      { name = "AWS_DEFAULT_REGION", value = var.region },
      { name = "PREDICTION_LOG_BUCKET", value = aws_s3_bucket.predictions.bucket },
    ]
    secrets = [{ name = "API_KEY", valueFrom = aws_ssm_parameter.api_key.arn }]
    # Same check as the Dockerfile, which ECS ignores. Loading the model is slow on 1/4 vCPU.
    healthCheck = {
      command = ["CMD", "python", "-c",
      "import urllib.request as u; u.urlopen('http://127.0.0.1:${local.port}/health', timeout=4)"]
      interval    = 15
      timeout     = 10
      retries     = 3
      startPeriod = 90
    }
    stopTimeout = 60 # time to upload the last prediction logs
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.api.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "api"
      }
    }
  }])
}

# Tells API Gateway where the healthy containers are, in place of a load balancer.
resource "aws_service_discovery_private_dns_namespace" "main" {
  name = "${local.name}.internal"
  vpc  = aws_vpc.main.id
}

resource "aws_service_discovery_service" "api" {
  name = "api"
  dns_config {
    namespace_id   = aws_service_discovery_private_dns_namespace.main.id
    routing_policy = "MULTIVALUE"
    dns_records {
      type = "SRV" # carries the port, which API Gateway needs
      ttl  = 10
    }
  }
  health_check_custom_config {}
  force_destroy = true

  # AWS never reports the empty block back, so without this every deployment would replace
  # the registry. The running container is then no longer listed, and the API answers 500.
  lifecycle { ignore_changes = [health_check_custom_config] }
}

resource "aws_ecs_service" "api" {
  name            = "api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = var.desired_count

  capacity_provider_strategy {
    capacity_provider = var.use_spot ? "FARGATE_SPOT" : "FARGATE"
    weight            = 1
  }

  network_configuration {
    subnets          = aws_subnet.public[*].id
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true
  }

  service_registries {
    registry_arn = aws_service_discovery_service.api.arn
    port         = local.port
  }

  # Start the new container before stopping the old one, and go back if it never gets healthy.
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  # The container needs the internet route to pull its image.
  depends_on = [aws_ecs_cluster_capacity_providers.main, aws_route.internet]
}
