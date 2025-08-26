#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/result.h>
#include <iostream>
#include <arrow/status.h>
#include <arrow/util/logging.h>
#include <arrow/array.h>
#include <arrow/builder.h>
#include <random>
#include <bits/stdc++.h>
class CustomMemoryPool : public arrow::MemoryPool {
public:
    CustomMemoryPool(){
        default_pool_=CreateDefault();
    }
    arrow::Status Allocate(int64_t size, int64_t alignment, uint8_t** out) override {
        std::cout<<"allocate:"<<size<<std::endl;
        if(free_space.count(size)){
            auto p=free_space.find(size);
            auto ret=p->second;
            free_space.erase(p);
            *out=ret;
            return arrow::Status::OK();
        }
        alloc_cnt++;
        
        return default_pool_->Allocate(size, alignment, out);
    }

    arrow::Status Reallocate(int64_t old_size, int64_t new_size, int64_t alignment,
                            uint8_t** ptr) override {
        std::cout<<"reallocate from :"<<old_size<<"   to :"<<new_size<<std::endl;
        return default_pool_->Reallocate(old_size, new_size, alignment, ptr);
    }

    void Free(uint8_t* buffer, int64_t size, int64_t alignment) override {
        {
            free_space.emplace(size,buffer);
            return;
        }
        free_cnt++;
        std::cout<<"free:"<<size<<std::endl;
        default_pool_->Free(buffer,size,alignment);
    }

    int64_t bytes_allocated() const override {
        return default_pool_->bytes_allocated();
    }

    int64_t total_bytes_allocated() const override {
        return default_pool_->total_bytes_allocated();
    }

    int64_t num_allocations() const {
        return default_pool_->num_allocations();
    }

    uint64_t alloc_cnt=0;
    uint64_t free_cnt=0;

    std::string backend_name() const override {
        return "CustomMemoryPool";
    }

private:
    std::unique_ptr<MemoryPool> default_pool_;
    std::multimap<int64_t,uint8_t*> free_space;
};

std::shared_ptr<arrow::ChunkedArray> compute(std::shared_ptr<arrow::ChunkedArray> project,CustomMemoryPool* mem_pool){
    // === 使用 compute::API 进行向量化操作 ===

    arrow::compute::ExecContext ctx(mem_pool);  // 执行上下文

    // ✅ 步骤1: 使用 split_pattern 按 "_" 拆分
    arrow::compute::SplitPatternOptions split_options("_",2);  // 最多拆成两段
    std::shared_ptr<arrow::ChunkedArray> split_result;
    {
        arrow::Result<arrow::Datum> result =
            arrow::compute::CallFunction("split_pattern", {arrow::Datum(project)}, &split_options, &ctx);
        ARROW_CHECK_OK(result.status());
        split_result = result->chunked_array();
    }

    // ✅ 步骤2: 提取每个 list 的第一个元素（index=0）
    auto index_scalar = std::make_shared<arrow::Int64Scalar>(0);  // 索引为 0
    std::shared_ptr<arrow::ChunkedArray> first_parts;
    {
        arrow::Result<arrow::Datum> result =
            arrow::compute::CallFunction("list_element", {arrow::Datum(split_result), arrow::Datum(index_scalar)}, &ctx);
        ARROW_CHECK_OK(result.status());
        first_parts = result->chunked_array();
    }
    return first_parts;
}

std::shared_ptr<arrow::ChunkedArray> create_test_data() {
    // 预定义一些单词片段用于拼接
    const std::vector<std::string> words = {
        "hello", "world", "foo", "bar", "baz", "qux", "test", "data", "example",
        "value", "item", "entry", "field", "col", "row", "temp", "tmp", "demo",
        "alpha", "beta", "gamma", "delta", "omega", "sigma", "quick", "brown",
        "jump", "run", "walk", "sleep", "eat", "drink", "code", "dev"
    };

    // 随机数生成器
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> num_strings_dist(1, 10);     // 1~10 个字符串
    std::uniform_int_distribution<> num_parts_dist(2, 5);        // 每个字符串 2~5 部分
    std::uniform_int_distribution<> word_index_dist(0, static_cast<int>(words.size()) - 1);

    arrow::StringBuilder builder;

    // 随机决定生成多少个字符串
    int num_strings = num_strings_dist(gen);
    for (int i = 0; i < num_strings; ++i) {
        int num_parts = num_parts_dist(gen);
        std::string joined;
        for (int j = 0; j < num_parts; ++j) {
            if (j > 0) joined += "_";
            joined += words[word_index_dist(gen)];
        }
        builder.Append(joined);
    }

    // Finish 构建 Array
    std::shared_ptr<arrow::Array> array;
    ARROW_CHECK_OK(builder.Finish(&array));

    // 构建 ChunkedArray（单个 chunk，也可以扩展为多个 chunk）
    std::vector<std::shared_ptr<arrow::Array>> chunks = {array};
    std::shared_ptr<arrow::ChunkedArray> project;
    auto result = arrow::ChunkedArray::Make(chunks);
    ARROW_CHECK_OK(result.status());
    project = std::move(result).ValueUnsafe();

    return project;
}

int main() {
    
    CustomMemoryPool* mem_pool=new CustomMemoryPool();
    std::vector<std::shared_ptr<arrow::ChunkedArray>> results;

    for(int i=0;i<10;i++){
        auto project=create_test_data();
        auto first_parts=compute(project,mem_pool);
        std::cout << "Result: " << first_parts->ToString() << std::endl;
        results.push_back(std::move(first_parts));
        
    }
    std::cout<<"total alloc:"<<mem_pool->alloc_cnt<<std::endl;

    std::cout<<"total free:"<<mem_pool->free_cnt<<std::endl;

    return 0;
}