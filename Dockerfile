FROM python:3.12-slim

WORKDIR /app

# 纯标准库实现，无第三方依赖；仅拷贝运行所需文件
COPY app/ ./app/

ENV PORT=8000
EXPOSE 8000

# 容器内以模块方式启动，导入路径稳定
CMD ["python", "-m", "app.server"]
