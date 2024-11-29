import boto3
import os
import subprocess
from botocore.exceptions import ClientError, WaiterError
from dotenv import load_dotenv

load_dotenv()

def create_ecr_repository(repository_name):
    """
    Cria um repositório ECR ou retorna o URI se já existir.
    """
    ecr_client = boto3.client(
        "ecr",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION"),
    )

    try:
        response = ecr_client.create_repository(
            repositoryName=repository_name,
            imageScanningConfiguration={"scanOnPush": True},
            imageTagMutability="MUTABLE",
        )
        print(f"ECR repository '{repository_name}' criado com sucesso.")
    except ecr_client.exceptions.RepositoryAlreadyExistsException:
        response = ecr_client.describe_repositories(repositoryNames=[repository_name])
        print(f"ECR repository '{repository_name}' já existe.")

    repository_uri = response['repositories'][0]['repositoryUri']
    print(f"Repository URI: {repository_uri}")
    return repository_uri

def build_and_push_docker_image(repository_uri):
    """
    Constrói a imagem Docker e envia para o ECR.
    """
    # Faça login no ECR
    print("Fazendo login no ECR...")
    login_command = subprocess.run([
        "aws", "ecr", "get-login-password",
        "--region", os.getenv("AWS_REGION")
    ], check=True, capture_output=True, text=True)
    password = login_command.stdout

    subprocess.run([
        "docker", "login",
        "--username", "AWS",
        "--password-stdin",
        repository_uri.split('/')[0]
    ], check=True, input=password, text=True)

    # Constrói a imagem Docker
    print("Construindo a imagem Docker...")
    subprocess.run([
        "docker", "build", "-t", "mlops-blismos-project", "-f", "Dockerfile-ECR-Docker", "."
    ], check=True)

    # Marca a imagem
    print("Marcando a imagem Docker...")
    subprocess.run([
        "docker", "tag",
        "mlops-blismos-project:latest",
        f"{repository_uri}:latest"
    ], check=True)

    # Envia a imagem para o ECR
    print("Enviando a imagem para o ECR...")
    subprocess.run([
        "docker", "push", f"{repository_uri}:latest"
    ], check=True)

    print("Imagem Docker construída e enviada para o ECR com sucesso.")

def create_lambda_function(function_name, image_uri, lambda_role_arn):
    """
    Cria ou atualiza uma função Lambda a partir de uma imagem Docker no ECR.
    Se a função já existir, ela será atualizada com a nova imagem.
    """
    lambda_client = boto3.client(
        "lambda",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION"),
    )

    # Verifica se a função já existe
    try:
        response = lambda_client.get_function(FunctionName=function_name)
        print(f"Função Lambda '{function_name}' já existe. Atualizando a função com a nova imagem.")

        # Atualiza a função Lambda com a nova imagem
        response = lambda_client.update_function_code(
            FunctionName=function_name,
            ImageUri=image_uri,
            Publish=True
        )

        # Espera até que a função esteja atualizada
        waiter = lambda_client.get_waiter('function_updated')
        print("Aguardando a conclusão da atualização da função Lambda...")
        waiter.wait(FunctionName=function_name)

        # Opcional: Atualiza a configuração da função se necessário
        response = lambda_client.update_function_configuration(
            FunctionName=function_name,
            Role=lambda_role_arn,
            Timeout=30,   # Tempo limite da função em segundos
            MemorySize=128  # Tamanho da memória da função em megabytes
        )

        print(f"Função Lambda '{function_name}' atualizada com sucesso.")
    except lambda_client.exceptions.ResourceNotFoundException:
        print(f"Função Lambda '{function_name}' não existe. Criando a função.")

        # Cria a função Lambda
        response = lambda_client.create_function(
            FunctionName=function_name,
            PackageType="Image",
            Code={"ImageUri": image_uri},
            Role=lambda_role_arn,
            Timeout=30,  # Tempo limite da função em segundos
            MemorySize=128,  # Tamanho da memória da função em megabytes
        )
        print(f"Função Lambda '{function_name}' criada com sucesso.")
    except WaiterError as e:
        print(f"Erro ao aguardar a atualização da função Lambda: {e}")
        return None

    print(f"Function ARN: {response['FunctionArn']}")
    return response['FunctionArn']

def create_api_gateway(function_name):
    """
    Cria ou atualiza um API Gateway que invoca a função Lambda.
    """
    api_client = boto3.client(
        'apigateway',
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION"),
    )

    # Verifica se a API já existe
    apis = api_client.get_rest_apis()
    api_name = f"{function_name}-api"
    api_id = None
    for item in apis['items']:
        if item['name'] == api_name:
            api_id = item['id']
            print(f"API Gateway '{api_name}' já existe. Utilizando a API existente.")
            break

    # Se a API não existir, cria uma nova
    if not api_id:
        response = api_client.create_rest_api(
            name=api_name,
            description=f"API para {function_name}",
        )
        api_id = response['id']
        print(f"API Gateway '{api_name}' criado com sucesso.")
        print(f"API ID: {api_id}")

    # Obtém o ID do recurso root
    resources = api_client.get_resources(restApiId=api_id)
    root_id = next(item['id'] for item in resources['items'] if item['path'] == '/')

    # Cria ou verifica se o método POST já existe no recurso root
    try:
        api_client.get_method(
            restApiId=api_id,
            resourceId=root_id,
            httpMethod='POST',
        )
        print("Método POST já existe no recurso root.")
    except api_client.exceptions.NotFoundException:
        api_client.put_method(
            restApiId=api_id,
            resourceId=root_id,
            httpMethod='POST',
            authorizationType='NONE',
        )
        print("Método POST criado no recurso root.")

    # Define ou atualiza a integração com a função Lambda
    lambda_arn = f"arn:aws:lambda:{os.getenv('AWS_REGION')}:{os.getenv('AWS_ACCOUNT_ID')}:function:{function_name}"

    api_client.put_integration(
        restApiId=api_id,
        resourceId=root_id,
        httpMethod='POST',
        type='AWS_PROXY',
        integrationHttpMethod='POST',
        uri=f'arn:aws:apigateway:{os.getenv("AWS_REGION")}:lambda:path/2015-03-31/functions/{lambda_arn}/invocations',
    )
    print("Integração com a função Lambda configurada ou atualizada.")

    # Implanta a API
    api_client.create_deployment(
        restApiId=api_id,
        stageName='prod',
    )
    print(f"API Gateway implantado no estágio 'prod'.")

    # Concede permissão ao API Gateway para invocar a função Lambda
    lambda_client = boto3.client(
        "lambda",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION"),
    )

    source_arn = f'arn:aws:execute-api:{os.getenv("AWS_REGION")}:{os.getenv("AWS_ACCOUNT_ID")}:{api_id}/*/POST/'

    try:
        lambda_client.add_permission(
            FunctionName=function_name,
            StatementId='apigateway-invoke-permissions',
            Action='lambda:InvokeFunction',
            Principal='apigateway.amazonaws.com',
            SourceArn=source_arn,
        )
        print("Permissão concedida ao API Gateway para invocar a função Lambda.")
    except lambda_client.exceptions.ResourceConflictException:
        print("Permissão já existe para o API Gateway invocar a função Lambda.")

    # Constrói a URL do endpoint da API
    api_url = f"https://{api_id}.execute-api.{os.getenv('AWS_REGION')}.amazonaws.com/prod"
    print(f"API URL: {api_url}")

    return api_url

def main():
    """
    Função principal para criar ou atualizar o repositório ECR, função Lambda e API Gateway.
    """
    repository_name = "mlops-blismos-project"  # Altere para o nome do seu repositório
    function_name = "predict-function-project-blismos"  # Altere para o nome da sua função
    lambda_role_arn = os.getenv("AWS_LAMBDA_ROLE_ARN")

    # Cria ou obtém o repositório ECR
    repository_uri = create_ecr_repository(repository_name)

    # Constrói e envia a imagem Docker para o ECR
    build_and_push_docker_image(repository_uri)

    # Assume que a imagem foi enviada e temos o URI da imagem
    image_uri = f"{repository_uri}:latest"

    # Cria ou atualiza a função Lambda a partir da imagem Docker
    function_arn = create_lambda_function(function_name, image_uri, lambda_role_arn)

    # Cria ou atualiza o API Gateway para invocar a função Lambda
    api_url = create_api_gateway(function_name)

    print(f"API Gateway URL: {api_url}")

if __name__ == "__main__":
    main()
