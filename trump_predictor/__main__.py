"""
Trump Predictor 启动入口
python -m trump_predictor
"""
import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        # 启动 Web 服务器
        import uvicorn
        port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
        print(f"\n🔮 Trump Predictor 启动中...")
        print(f"   打开浏览器访问: http://localhost:{port}")
        print(f"   按 Ctrl+C 停止\n")
        uvicorn.run(
            "trump_predictor.server:app",
            host="0.0.0.0",
            port=port,
            reload=True,
        )
    else:
        print("用法:")
        print("  python -m trump_predictor serve [port]   启动 Web 界面")
        print("")
        print("示例:")
        print("  python -m trump_predictor serve          # 在 8000 端口启动")
        print("  python -m trump_predictor serve 3000     # 在 3000 端口启动")


if __name__ == "__main__":
    main()
