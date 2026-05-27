

python benchmark_attribute_test_v2.py --model models/BeautyGPT --temperature 0.1 --top_p 0.9 --out-json beauty_benchmark/attribute/BeautyGPT/attr45_results.json --out-xlsx beauty_benchmark/attribute/BeautyGPT/attr45_results.xlsx
python benchmark_knowledge_test_v2.py --model models/BeautyGPT --temperature 0.1 --top_p 0.9 
python benchmark_predict_test_v2.py --model models/BeautyGPT --temperature 0.1 --top_p 0.9 --save-json  --prompt "请给图中人脸的美丽程度从1.0到5.0分打分，只输出一个数字。"

# python benchmark_attribute_test_v2.py --model models/BeautyGPT-stadge2 --temperature 0 --top_p 1.0 --out-json beauty_benchmark/attribute/BeautyGPT-stadge2/attr45_results.json --out-xlsx beauty_benchmark/attribute/BeautyGPT-stadge2/attr45_results.xlsx
# python benchmark_knowledge_test_v2.py --model models/BeautyGPT-stadge2 --temperature 0 --top_p 1.0 
# python benchmark_predict_test_v2.py --model models/BeautyGPT-stadge2 --temperature 0 --top_p 1.0 --save-json --prompt "请给图中人脸的美丽程度从1.0到5.0分打分，只输出一个数字。"


