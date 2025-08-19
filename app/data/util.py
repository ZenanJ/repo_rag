import glob
import adalflow as adal
from adalflow.core.types import Document, List
from adalflow.components.data_process import TextSplitter, ToEmbeddings
from adalflow.core.db import LocalDB
import logging
import os
import subprocess
from mtypes.types import Service, ModelConfig,RepoConfig,DEFAULT_EXCLUDED_DIRS, DEFAULT_EXCLUDED_FILES
import tiktoken
from typing import Dict
from datetime import datetime
from random import randint
import base64
import zipfile
import shutil

# Configure logging
logger = logging.getLogger(__name__)

# Maximum token limit for embedding models
MAX_EMBEDDING_TOKENS = 8192

def count_tokens(text: str) -> int:
    """
    Count the number of tokens in a text string using tiktoken.

    Args:
        text (str): The text to count tokens for.
        local_ollama (bool, optional): Whether using local Ollama embeddings. Default is False.

    Returns:
        int: The number of tokens in the text.
    """
    try:
        # 估算！-> 使用OpenAI的embedding模型计算token数
        encoding = tiktoken.encoding_for_model("text-embedding-3-small")
        return len(encoding.encode(text))
    except Exception as e:
        # Fallback to a simple approximation if tiktoken fails
        logger.warning(f"Error counting tokens with tiktoken: {e}")
        # Rough approximation: 4 characters per token
        return len(text) // 4

# Helper function to get adalflow root path
def get_adalflow_default_root_path()->str:
    return os.path.expanduser(os.path.join("~", ".adalflow"))

REPO_CACHED_DIR = os.path.join(get_adalflow_default_root_path(), "repos")
DB_CACHED_DIR = os.path.join(get_adalflow_default_root_path(), "databases")



def download_repo(service: Service) -> str:
    """
    Downloads a Git repository (GitHub, GitLab, or Bitbucket) to a specified local path.

    Args:
        repo_url (str): The URL of the Git repository to clone.
        local_path (str): The local directory where the repository will be cloned.
        access_token (str, optional): Access token for private repositories.

    Returns:
        str: The output message from the `git` command.
    """
    try:
        local_path = os.path.join(REPO_CACHED_DIR, str(service.ServiceID))
        # Check if Git is installed
        logger.info(f"Preparing to clone repository to {local_path}")
        subprocess.run(
            ["git", "--version"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Check if repository already exists
        if os.path.exists(local_path) and os.listdir(local_path):
            # Directory exists and is not empty
            logger.warning(f"Repository already exists at {local_path}. Using existing repository.")
            return f"Using existing repository at {local_path}"

        # Ensure the local path exists
        os.makedirs(local_path, exist_ok=True)

        # Prepare the clone URL with access token if provided
        clone_url = service.Url
        # Clone the repository
        logger.info(f"Cloning repository from {service.Url} to {local_path}")
        # We use repo_url in the log to avoid exposing the token in logs
        result = subprocess.run(
            ["git", "clone", clone_url, local_path],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        logger.info("Repository cloned successfully")
        return local_path

    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode('utf-8')
        raise ValueError(f"Error during cloning: {error_msg}")
    except Exception as e:
        raise ValueError(f"An unexpected error occurred: {str(e)}")

def read_all_documents(path: str,repo_config: RepoConfig):
    """
    Recursively reads all documents in a directory and its subdirectories.

    Args:
        path (str): The root directory path.
        local_ollama (bool): Whether to use local Ollama for token counting. Default is False.
        excluded_dirs (List[str], optional): List of directories to exclude from processing.
            Overrides the default configuration if provided.
        excluded_files (List[str], optional): List of file patterns to exclude from processing.
            Overrides the default configuration if provided.
        included_dirs (List[str], optional): List of directories to include exclusively.
            When provided, only files in these directories will be processed.
        included_files (List[str], optional): List of file patterns to include exclusively.
            When provided, only files matching these patterns will be processed.

    Returns:
        list: A list of Document objects with metadata.
    """
    documents = []
    # File extensions to look for, prioritizing code files
    code_extensions = [".py", ".js", ".ts", ".java", ".cpp", ".c", ".h", ".hpp", ".go", ".rs",
                       ".jsx", ".tsx", ".html", ".css", ".php", ".swift", ".cs"]
    doc_extensions = [".md", ".txt", ".rst", ".json", ".yaml", ".yml"]

    # Exclusion mode: use default exclusions plus any additional ones
    final_excluded_dirs = set(DEFAULT_EXCLUDED_DIRS + repo_config.ExcludedDirs)
    final_excluded_files = set(DEFAULT_EXCLUDED_FILES + repo_config.ExcludedFiles)

    # Convert back to lists for compatibility
    excluded_dirs = list(final_excluded_dirs)
    excluded_files = list(final_excluded_files)

    logger.info(f"Using exclusion mode")
    logger.info(f"Excluded directories: {excluded_dirs}")
    logger.info(f"Excluded files: {excluded_files}")

    logger.info(f"Reading documents from {path}")

    def should_process_file(file_path: str,excluded_dirs: List[str], excluded_files: List[str]) -> bool:
        """
        Determine if a file should be processed based on inclusion/exclusion rules.

        Args:
            file_path (str): The file path to check
            use_inclusion (bool): Whether to use inclusion mode
            included_dirs (List[str]): List of directories to include
            included_files (List[str]): List of files to include
            excluded_dirs (List[str]): List of directories to exclude
            excluded_files (List[str]): List of files to exclude

        Returns:
            bool: True if the file should be processed, False otherwise
        """
        file_path_parts = os.path.normpath(file_path).split(os.sep)
        file_name = os.path.basename(file_path)

        # Exclusion mode: file must not be in excluded directories or match excluded files
        is_excluded = False

        # Check if file is in an excluded directory
        for excluded in excluded_dirs:
            clean_excluded = excluded.strip("./").rstrip("/")
            if clean_excluded in file_path_parts:
                is_excluded = True
                break

        # Check if file matches excluded file patterns
        if not is_excluded:
            for excluded_file in excluded_files:
                if file_name == excluded_file:
                    is_excluded = True
                    break

        return not is_excluded

    # Process code files first
    for ext in code_extensions:
        files = glob.glob(f"{path}/**/*{ext}", recursive=True)
        for file_path in files:
            # Check if file should be processed based on inclusion/exclusion rules
            if not should_process_file(file_path, excluded_dirs, excluded_files):
                continue

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    relative_path = os.path.relpath(file_path, path)

                    # Determine if this is an implementation file
                    is_implementation = (
                        not relative_path.startswith("test_")
                        and not relative_path.startswith("app_")
                        and "test" not in relative_path.lower()
                    )

                    doc = Document(
                        text=content,
                        meta_data={
                            "file_path": relative_path,
                            "type": ext[1:],
                            "is_code": True,
                            "is_implementation": is_implementation,
                            "title": relative_path,
                            "token_count": MAX_EMBEDDING_TOKENS,
                        },
                    )
                    documents.append(doc)
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")

    # Then process documentation files
    for ext in doc_extensions:
        files = glob.glob(f"{path}/**/*{ext}", recursive=True)
        for file_path in files:
            # Check if file should be processed based on inclusion/exclusion rules
            if not should_process_file(file_path, excluded_dirs, excluded_files):
                continue

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    relative_path = os.path.relpath(file_path, path)

                    doc = Document(
                        text=content,
                        meta_data={
                            "file_path": relative_path,
                            "type": ext[1:],
                            "is_code": False,
                            "is_implementation": False,
                            "title": relative_path,
                            "token_count": MAX_EMBEDDING_TOKENS,
                        },
                    )
                    documents.append(doc)
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")

    logger.info(f"Found {len(documents)} documents")
    return documents

def prepare_data_pipeline(embedder_transformer : ToEmbeddings,embedder_config: ModelConfig):
    """
    Creates and returns the data transformation pipeline.

    Args:
        local_ollama (bool): Whether to use local Ollama for embedding (default: False)

    Returns:
        adal.Sequential: The data transformation pipeline
    """
    splitter_config = embedder_config.Args["text_splitter"]
    splitter = TextSplitter(**splitter_config)
    data_transformer = adal.Sequential(
        splitter, embedder_transformer
    )  # sequential will chain together splitter and embedder
    return data_transformer

def transform_documents_and_save_to_db(
    documents: List[Document], db_path: str, embedder_transformer : ToEmbeddings,embedder_config: ModelConfig
) -> LocalDB:
    """
    Transforms a list of documents and saves them to a local database.

    Args:
        documents (list): A list of `Document` objects.
        db_path (str): The path to the local database file.
        local_ollama (bool): Whether to use local Ollama for embedding (default: False)
    """
    # Get the data transformer
    data_transformer = prepare_data_pipeline(embedder_transformer,embedder_config)

    # Save the documents to a local database
    db = LocalDB()
    db.register_transformer(transformer=data_transformer, key="split_and_embed")
    db.load(documents)
    db.transform(key="split_and_embed")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    db.save_state(filepath=db_path)
    return db

def parse_repo_struct_from_local(service_id: int) -> Dict[str, str]:
    try:
        repo_local_path = os.path.join(REPO_CACHED_DIR, str(service_id))

        if not os.path.exists(repo_local_path):
            logger.warning(f"Repository not found: {repo_local_path}")
            raise Exception(f"Repository not found: {repo_local_path}")
        
        logger.info(f"Processing repository at: {repo_local_path}")
        file_tree_lines = []
        readme_content = ""

        for root, dirs, files in os.walk(repo_local_path):
            # Exclude hidden dirs/files and virtual envs
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__' and d != 'node_modules' and d != '.venv']
            for file in files:
                if file.startswith('.') or file == '__init__.py' or file == '.DS_Store':
                    continue
                rel_dir = os.path.relpath(root, repo_local_path)
                rel_file = os.path.join(rel_dir, file) if rel_dir != '.' else file
                file_tree_lines.append(rel_file)
                # Find README.md (case-insensitive)
                if file.lower() == 'readme.md' and not readme_content:
                    try:
                        with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                            readme_content = f.read()
                    except Exception as e:
                        logger.warning(f"Could not read README.md: {str(e)}")
                        readme_content = ""

        file_tree_str = '\n'.join(sorted(file_tree_lines))
        return {"file_tree": file_tree_str, "readme": readme_content}
    except Exception as e:
        logger.error(f"Error processing repository: {str(e)}")
        raise Exception(f"Error processing repository: {str(e)}")

def parse_code_zip_to_repo(data: str, ServiceId: int) -> str:
    """
    Parse base64 encoded zip data and extract it to the REPO_CACHED_DIR.
    
    Args:
        data (str): Base64 encoded zip data
        ServiceId (int): Service ID to create a unique directory
        
    Returns:
        str: Path to the extracted directory
    """
    try:
        # Decode base64 data
        code_zip = base64.b64decode(data)
        
        # Create temporary zip file
        temp_zip_path = f"code_{ServiceId}.zip"
        with open(temp_zip_path, "wb") as f:
            f.write(code_zip)
        
        # Create temporary extraction directory
        temp_extract_dir = f"temp_extract_{ServiceId}"
        os.makedirs(temp_extract_dir, exist_ok=True)
        
        # Extract zip file to temporary directory
        with zipfile.ZipFile(temp_zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_extract_dir)
        
        # Check the structure of extracted content
        extracted_items = os.listdir(temp_extract_dir)
        
        # Create final target directory in REPO_CACHED_DIR
        target_dir = os.path.join(REPO_CACHED_DIR, str(ServiceId))
        os.makedirs(target_dir, exist_ok=True)
        
        # If there's only one item and it's a directory, use it as the root
        if len(extracted_items) == 1 and os.path.isdir(os.path.join(temp_extract_dir, extracted_items[0])):
            # Move contents of the root directory to target directory
            root_dir = os.path.join(temp_extract_dir, extracted_items[0])
            for item in os.listdir(root_dir):
                src_path = os.path.join(root_dir, item)
                dst_path = os.path.join(target_dir, item)
                if os.path.isdir(src_path):
                    if os.path.exists(dst_path):
                        shutil.rmtree(dst_path)
                    shutil.move(src_path, dst_path)
                else:
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                    shutil.move(src_path, dst_path)
        else:
            # Multiple items or files at root level, move all to target directory
            for item in extracted_items:
                src_path = os.path.join(temp_extract_dir, item)
                dst_path = os.path.join(target_dir, item)
                if os.path.isdir(src_path):
                    if os.path.exists(dst_path):
                        shutil.rmtree(dst_path)
                    shutil.move(src_path, dst_path)
                else:
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                    shutil.move(src_path, dst_path)
        
        # Clean up temporary files and directories
        os.remove(temp_zip_path)
        shutil.rmtree(temp_extract_dir, ignore_errors=True)

        logger.info(f"Successfully extracted zip to {target_dir}")
        return target_dir
        
    except Exception as e:
        logger.error(f"Error parsing zip file for service {ServiceId}: {e}")
        # Clean up temporary files
        if os.path.exists(temp_zip_path):
            os.remove(temp_zip_path)
        if os.path.exists(f"temp_extract_{ServiceId}"):
            shutil.rmtree(f"temp_extract_{ServiceId}", ignore_errors=True)
        raise Exception(f"Failed to parse zip file: {str(e)}")

def gen_version()->str:
    datetime_str = datetime.now().strftime("%Y%m%d.%H%M%S")
    random_str = str(randint(1000,9999))
    return f"v{datetime_str}.{random_str}.temp"


if __name__ == "__main__":
    # zip_path = "C:/Users/dczZ/Desktop/aichart.zip"
    # with open(zip_path, "rb") as f:
    #     data = f.read()
    # base64_data = base64.b64encode(data).decode('utf-8')
    pass