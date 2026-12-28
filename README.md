# 金融研报深度解析 Agent｜安全修订版

## 先处理已经泄露的密钥（必须）
1. 在阿里云百炼控制台的 API Key 管理页面，撤销/删除或重置曾经写在 GitHub 的旧密钥。不要仅在代码中删除。
2. 查看账单、调用明细及异常使用量；如疑似存在未经授权的消费，保存记录并联系阿里云客服。
3. 在 DeepSeek 开放平台（https://platform.deepseek.com/）新建仅供此应用使用的 API Key。不要发在聊天、GitHub、作业附件或截图中。
4. 为 DeepSeek 账户尽可能设置服务端用量限制、消费预警或预算。具体能力和计费方式以控制台为准；消费预警通常不是硬性停机限额。

## 替换原项目
把 app.py、requirements.txt、.gitignore、.streamlit/config.toml 放入原仓库根目录（替换对应文件）。不要上传含真实密钥的 secrets.toml。

登录 Streamlit Community Cloud (https://share.streamlit.io/)，找到现有应用的 App settings → Secrets，填入：
    
    DEEPSEEK_API_KEY = "换成新密钥"
    APP_ACCESS_PASSWORD = "设置一个至少16位的随机密码"

保存配置并重新启动应用。把访问密码通过私下渠道交给老师即可；不要把它写入源码或与公开链接一起发布。
如果老师必须免登录访问，请先考虑 Streamlit 平台的私有访问/指定用户功能或独立认证，而不是删除本项目的密码保护。

官方 Secrets 指南：
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management

## 本地运行
安装 Python 后，在项目目录运行：

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

本地配置方式：手动创建 .streamlit/secrets.toml，内容同上；该文件已被 .gitignore 排除。也支持服务器环境变量。请先填写实际私密值，再启动。

## 修订内容与限制
- 使用 DeepSeek 官方 Chat Completions API，模型为 deepseek-flash（V4.1 Flash）；关闭思考模式以控制生成长度和成本。请在 Secrets 中移除旧 DASHSCOPE_API_KEY，保留 APP_ACCESS_PASSWORD。
- 保留原来的三个分析模式、关注赛道、PDF/TXT参考资料、对话、模型情绪评分。
- 只有通过密码验证的会话才能调用模型或处理文档；缺少密钥/密码时默认拒绝访问。
- 共享进程限额：每天最多60次模型请求（UTC日期）、60秒内最多6次、最多2个并发请求。一个成功的提问、情绪评分可能消耗两次请求。
- 单会话最多15次提问；每次输入最多4000字符，最近对话上下文最多12000字符，文档总量最多24000字符，每次最大生成1200 token。PDF/TXT最多4个，每个5MB，PDF最多30页。
- 错误提示隐藏底层异常；退出登录清空会话。
- 输入文本及提取的文档会发送给 DeepSeek 官方 API，请勿上传机密资料。
- 进程内计数在休眠、重启或多实例部署时不具有持久性；不能替代供应商的硬限额或持久化限流，无法保证零费用。
- 删除当前版本中的旧密钥不代表 Git 历史中的密钥消失。必须先撤销旧密钥；如要彻底清理历史，请备份并在确认影响协作者后按 GitHub 官方方法操作，不要随意强推。
- 原项目使用全文拼接方式而非正式向量检索；该版保留此轻量文档分析工作流。
- 已通过 Python 语法检查及 Streamlit 模拟测试（密码门禁、错误密码、模拟问答、情绪评分、退出登录），未使用真实密钥或产生实际API调用。

## 测试
项目目录执行：

    python test_api.py

测试采用假的环境变量和 mock，不访问实际模型服务、不产生模型费用。
