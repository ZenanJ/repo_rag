#!/usr/bin/env python3
"""
Git Webhook服务器
支持GitHub、GitLab等Git平台的webhook，实现知识库自动更新
"""

import os
import json
import hmac
import hashlib
from typing import Dict, Any, Optional
from flask import Flask, request, jsonify
from threading import Thread
import time

from app.main import CodeRAGSystem
from app.utils.logger import get_logger
from app.config import config

logger = get_logger(__name__)

class WebhookServer:
    """Git Webhook服务器"""
    
    def __init__(self, host: str = '0.0.0.0', port: int = 8080, secret: str = None):
        self.host = host
        self.port = port
        self.secret = secret
        self.app = Flask(__name__)
        self.rag_systems: Dict[str, CodeRAGSystem] = {}
        self.setup_routes()
    
    def setup_routes(self):
        """设置路由"""
        
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """健康检查"""
            return jsonify({
                'status': 'healthy',
                'timestamp': time.time(),
                'registered_repos': len(self.rag_systems)
            })
        
        @self.app.route('/webhook/github', methods=['POST'])
        def github_webhook():
            """GitHub webhook处理"""
            return self.handle_github_webhook()
        
        @self.app.route('/webhook/gitlab', methods=['POST'])
        def gitlab_webhook():
            """GitLab webhook处理"""
            return self.handle_gitlab_webhook()
        
        @self.app.route('/register', methods=['POST'])
        def register_repository():
            """注册仓库"""
            return self.register_repo()
        
        @self.app.route('/unregister', methods=['POST'])
        def unregister_repository():
            """注销仓库"""
            return self.unregister_repo()
        
        @self.app.route('/repos', methods=['GET'])
        def list_repositories():
            """列出已注册的仓库"""
            return jsonify({
                'repositories': [
                    {
                        'git_url': rag.git_manager.repo_url if rag.git_manager else None,
                        'branch': rag.git_manager.branch if rag.git_manager else None,
                        'local_path': rag.repo_path,
                        'last_commit': rag.git_manager.get_current_commit() if rag.git_manager else None
                    }
                    for repo_id, rag in self.rag_systems.items()
                ]
            })
    
    def verify_github_signature(self, payload: bytes, signature: str) -> bool:
        """验证GitHub webhook签名"""
        if not self.secret:
            return True
        
        expected_signature = 'sha256=' + hmac.new(
            self.secret.encode('utf-8'),
            payload,
            hashlib.sha256
        ).hexdigest()
        
        return hmac.compare_digest(expected_signature, signature)
    
    def verify_gitlab_signature(self, payload: bytes, signature: str) -> bool:
        """验证GitLab webhook签名"""
        if not self.secret:
            return True
        
        expected_signature = hmac.new(
            self.secret.encode('utf-8'),
            payload,
            hashlib.sha256
        ).hexdigest()
        
        return hmac.compare_digest(expected_signature, signature)
    
    def handle_github_webhook(self):
        """处理GitHub webhook"""
        try:
            # 验证签名
            signature = request.headers.get('X-Hub-Signature-256', '')
            if not self.verify_github_signature(request.data, signature):
                logger.warning("Invalid GitHub webhook signature")
                return jsonify({'error': 'Invalid signature'}), 401
            
            # 解析payload
            payload = request.get_json()
            if not payload:
                return jsonify({'error': 'Invalid payload'}), 400
            
            # 检查事件类型
            event_type = request.headers.get('X-GitHub-Event')
            if event_type != 'push':
                logger.info(f"Ignoring GitHub event: {event_type}")
                return jsonify({'message': 'Event ignored'}), 200
            
            # 提取仓库信息
            repo_url = payload.get('repository', {}).get('clone_url')
            branch = payload.get('ref', '').replace('refs/heads/', '')
            
            if not repo_url:
                return jsonify({'error': 'Repository URL not found'}), 400
            
            # 更新知识库
            result = self.update_repository(repo_url, branch)
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"Error handling GitHub webhook: {e}")
            return jsonify({'error': str(e)}), 500
    
    def handle_gitlab_webhook(self):
        """处理GitLab webhook"""
        try:
            # 验证签名
            signature = request.headers.get('X-Gitlab-Token', '')
            if self.secret and signature != self.secret:
                logger.warning("Invalid GitLab webhook token")
                return jsonify({'error': 'Invalid token'}), 401
            
            # 解析payload
            payload = request.get_json()
            if not payload:
                return jsonify({'error': 'Invalid payload'}), 400
            
            # 检查事件类型
            event_type = payload.get('object_kind')
            if event_type != 'push':
                logger.info(f"Ignoring GitLab event: {event_type}")
                return jsonify({'message': 'Event ignored'}), 200
            
            # 提取仓库信息
            repo_url = payload.get('project', {}).get('git_http_url')
            branch = payload.get('ref', '').replace('refs/heads/', '')
            
            if not repo_url:
                return jsonify({'error': 'Repository URL not found'}), 400
            
            # 更新知识库
            result = self.update_repository(repo_url, branch)
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"Error handling GitLab webhook: {e}")
            return jsonify({'error': str(e)}), 500
    
    def update_repository(self, repo_url: str, branch: str) -> Dict[str, Any]:
        """更新仓库知识库"""
        repo_id = self.get_repo_id(repo_url, branch)
        
        if repo_id not in self.rag_systems:
            logger.warning(f"Repository not registered: {repo_url}#{branch}")
            return {
                'status': 'error',
                'message': f'Repository not registered: {repo_url}#{branch}'
            }
        
        try:
            rag_system = self.rag_systems[repo_id]
            
            # 在后台线程中更新，避免阻塞webhook响应
            def update_task():
                try:
                    logger.info(f"Starting update for {repo_url}#{branch}")
                    result = rag_system.update_from_git(force=False)
                    if result['status'] == 'success':
                        if result['updated']:
                            logger.info(f"Successfully updated {repo_url}#{branch}")
                        else:
                            logger.info(f"No updates for {repo_url}#{branch}")
                    else:
                        logger.error(f"Failed to update {repo_url}#{branch}: {result['error']}")
                except Exception as e:
                    logger.error(f"Error in update task for {repo_url}#{branch}: {e}")
            
            # 启动后台更新任务
            Thread(target=update_task, daemon=True).start()
            
            return {
                'status': 'success',
                'message': f'Update started for {repo_url}#{branch}'
            }
            
        except Exception as e:
            logger.error(f"Error updating repository {repo_url}#{branch}: {e}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def register_repo(self):
        """注册仓库"""
        try:
            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid request data'}), 400
            
            git_url = data.get('git_url')
            branch = data.get('branch', 'main')
            
            if not git_url:
                return jsonify({'error': 'git_url is required'}), 400
            
            repo_id = self.get_repo_id(git_url, branch)
            
            if repo_id in self.rag_systems:
                return jsonify({
                    'status': 'success',
                    'message': 'Repository already registered'
                }), 200
            
            # 创建RAG系统实例
            rag_system = CodeRAGSystem(git_url=git_url, branch=branch)
            self.rag_systems[repo_id] = rag_system
            
            logger.info(f"Registered repository: {git_url}#{branch}")
            
            return jsonify({
                'status': 'success',
                'message': f'Repository registered: {git_url}#{branch}',
                'repo_id': repo_id
            })
            
        except Exception as e:
            logger.error(f"Error registering repository: {e}")
            return jsonify({'error': str(e)}), 500
    
    def unregister_repo(self):
        """注销仓库"""
        try:
            data = request.get_json()
            if not data:
                return jsonify({'error': 'Invalid request data'}), 400
            
            git_url = data.get('git_url')
            branch = data.get('branch', 'main')
            
            if not git_url:
                return jsonify({'error': 'git_url is required'}), 400
            
            repo_id = self.get_repo_id(git_url, branch)
            
            if repo_id in self.rag_systems:
                del self.rag_systems[repo_id]
                logger.info(f"Unregistered repository: {git_url}#{branch}")
                return jsonify({
                    'status': 'success',
                    'message': f'Repository unregistered: {git_url}#{branch}'
                })
            else:
                return jsonify({
                    'status': 'error',
                    'message': 'Repository not found'
                }), 404
                
        except Exception as e:
            logger.error(f"Error unregistering repository: {e}")
            return jsonify({'error': str(e)}), 500
    
    def get_repo_id(self, git_url: str, branch: str) -> str:
        """生成仓库ID"""
        return f"{git_url}#{branch}"
    
    def run(self, debug: bool = False):
        """启动webhook服务器"""
        logger.info(f"Starting webhook server on {self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, debug=debug)

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Git Webhook Server for RAG Knowledge Base')
    parser.add_argument('--host', default='0.0.0.0', help='Server host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8080, help='Server port (default: 8080)')
    parser.add_argument('--secret', help='Webhook secret for signature verification')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    # 创建并启动webhook服务器
    server = WebhookServer(
        host=args.host,
        port=args.port,
        secret=args.secret
    )
    
    try:
        server.run(debug=args.debug)
    except KeyboardInterrupt:
        logger.info("Webhook server stopped")

if __name__ == '__main__':
    main()