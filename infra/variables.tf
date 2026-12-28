variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image_tag" {
  description = "Tag of the image to run: the commit it was built from. Older tags roll back."
  type        = string
}

variable "desired_count" {
  description = "Containers to run. 0 pauses the API, and stops most of the cost."
  type        = number
  default     = 1
}

variable "cpu" {
  description = "CPU units per container (1024 = 1 vCPU)."
  type        = number
  default     = 256
}

variable "memory" {
  description = "MiB per container. The API peaked at 234 MB when scoring batches of 1,000 loans."
  type        = number
  default     = 512
}

variable "use_spot" {
  description = "Run on spare capacity: much cheaper, but AWS may stop the container at any time."
  type        = bool
  default     = false
}

variable "rate_limit" {
  description = <<-EOT
    Requests per second allowed for the whole API; more get a 429. In the load test, 0.25 vCPU
    kept up with 15 and queued for seconds at 20. Raise this only together with cpu.
  EOT
  type        = number
  default     = 10
}

variable "rate_burst" {
  type    = number
  default = 20
}

variable "api_key_version" {
  description = "Raise by one to replace the API key."
  type        = number
  default     = 1
}

variable "log_retention_days" {
  description = "Prediction logs hold applicants' income and credit score, so they expire."
  type        = number
  default     = 90
}
