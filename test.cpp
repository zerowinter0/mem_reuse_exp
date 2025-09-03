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
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

arrow::Status SaveMultipleChunkedArrays(
    const std::vector<std::shared_ptr<arrow::ChunkedArray>>& chunked_arrays,
    const std::string& file_path) {

    // 定义 Schema（假设所有 ChunkedArray 的类型一致）
    auto schema = arrow::schema({arrow::field("value", chunked_arrays[0]->type())});

    // 打开输出文件
    std::shared_ptr<arrow::io::FileOutputStream> outfile;
    ARROW_ASSIGN_OR_RAISE(outfile, arrow::io::FileOutputStream::Open(file_path));

    // 创建 IPC Writer
    std::shared_ptr<arrow::ipc::RecordBatchWriter> writer;
    ARROW_ASSIGN_OR_RAISE(writer, arrow::ipc::MakeFileWriter(outfile, schema));

    for (const auto& chunked_array : chunked_arrays) {
        // 构建 RecordBatch（每个 ChunkedArray 作为一个 batch）
        auto batch = arrow::RecordBatch::Make(
            schema,
            chunked_array->length(),
            {chunked_array->chunks()}
        );

        // 写入当前 batch
        ARROW_RETURN_NOT_OK(writer->WriteRecordBatch(*batch));
    }

    // 关闭 writer
    ARROW_RETURN_NOT_OK(writer->Close());
    return outfile->Close();
}
arrow::Result<std::vector<std::shared_ptr<arrow::ChunkedArray>>> LoadMultipleChunkedArrays(
    const std::string& file_path) {

    // 打开输入文件
    std::shared_ptr<arrow::io::ReadableFile> infile;
    ARROW_ASSIGN_OR_RAISE(infile, arrow::io::ReadableFile::Open(file_path));

    // 读取 IPC 文件
    std::shared_ptr<arrow::ipc::RecordBatchFileReader> reader;
    ARROW_ASSIGN_OR_RAISE(reader, arrow::ipc::RecordBatchFileReader::Open(infile));

    int num_batches = reader->num_record_batches();

    std::vector<std::shared_ptr<arrow::ChunkedArray>> result;

    for (int i = 0; i < num_batches; ++i) {
        ARROW_ASSIGN_OR_RAISE(auto batch, reader->ReadRecordBatch(i));

        // 提取字段 0（假设只有一个字段）
        auto column = batch->column(0);

        // 转换为 ChunkedArray
        result.emplace_back(std::make_shared<arrow::ChunkedArray>(column));
    }

    return result;
}
class CustomMemoryPool : public arrow::MemoryPool {
public:
    CustomMemoryPool(){
        default_pool_=CreateDefault();
    }
    arrow::Status Allocate(int64_t size, int64_t alignment, uint8_t** out) override {
        // auto p=&free_space[size];
        // if(p->size()){
        //     *out=p->back();
        //     p->pop_back();
        //     return arrow::Status::OK();
        // }
        //std::cout<<"allocate:"<<size<<std::endl;
        alloc_cnt.fetch_add(1);
        
        return default_pool_->Allocate(size, alignment, out);
    }

    arrow::Status Reallocate(int64_t old_size, int64_t new_size, int64_t alignment,
                            uint8_t** ptr) override {
        // {
        //     free_space[old_size].push_back(*ptr);
        //     auto p=&free_space[new_size];
        //     if(p->size()){
        //         *ptr=p->back();
        //         p->pop_back();
        //         return arrow::Status::OK();
        //     }
        // }
        
        //std::cout<<"reallocate from :"<<old_size<<"   to :"<<new_size<<std::endl;
        re_cnt.fetch_add(1);
        return default_pool_->Allocate(new_size, alignment, ptr);
    }

    void Free(uint8_t* buffer, int64_t size, int64_t alignment) override {
        // {
        //     free_space[size].push_back(buffer);
        //     return;
        // }
        free_cnt.fetch_add(1);
        //std::cout<<"free:"<<size<<std::endl;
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

    std::atomic<uint64_t> alloc_cnt{0};
    std::atomic<uint64_t> free_cnt{0};
    std::atomic<uint64_t> re_cnt{0};

    std::string backend_name() const override {
        return "CustomMemoryPool";
    }

private:
    mutable std::mutex mutex_;
    std::unique_ptr<MemoryPool> default_pool_;
    std::unordered_map<int64_t,std::vector<uint8_t*>> free_space;
};
std::shared_ptr<arrow::ChunkedArray> fast_extract_first_part(
    std::shared_ptr<arrow::ChunkedArray> input,
    arrow::MemoryPool* pool) {

    auto string_array = std::dynamic_pointer_cast<arrow::StringArray>(input->chunk(0));

    arrow::StringBuilder builder(pool);

    //builder.Reserve(4096);
    // bitmap:4096位是否是null，vector<int>:4096个字符串分别在内存空间里的起始位置，char[]：内存空间，用于存放真实数据，需要用memcpy将结果存进去
    ARROW_CHECK_OK(builder.Resize(input->length())); // ← 预分配 offset buffer

    for (int64_t i = 0; i < string_array->length(); ++i) {
        // if (string_array->IsNull(i)) {
        //     ARROW_CHECK_OK(builder.AppendNull());
        //     continue;
        // }
        std::string_view sv(string_array->GetView(i));
        auto pos = sv.find('_');
        if (pos == std::string_view::npos) {
            ARROW_CHECK_OK(builder.Append(sv.data(), sv.size()));
        } else {
            ARROW_CHECK_OK(builder.Append(sv.data(), pos));
        }
    }

    std::shared_ptr<arrow::Array> result;
    ARROW_CHECK_OK(builder.Finish(&result));
    return std::make_shared<arrow::ChunkedArray>(result);
}
std::shared_ptr<arrow::ChunkedArray> compute(std::shared_ptr<arrow::ChunkedArray> project,CustomMemoryPool* mem_pool){
    // === 使用 compute::API 进行向量化操作 ===
    return fast_extract_first_part(project,mem_pool);
    // arrow::compute::ExecContext ctx(mem_pool);  // 执行上下文

    // // ✅ 步骤1: 使用 split_pattern 按 "_" 拆分
    // arrow::compute::SplitPatternOptions split_options("_",2);  // 最多拆成两段
    // std::shared_ptr<arrow::ChunkedArray> split_result;
    // {
    //     arrow::Result<arrow::Datum> result =
    //         arrow::compute::CallFunction("split_pattern", {arrow::Datum(project)}, &split_options, &ctx);
    //     ARROW_CHECK_OK(result.status());
    //     split_result = result->chunked_array();
    // }

    // // ✅ 步骤2: 提取每个 list 的第一个元素（index=0）
    // auto index_scalar = std::make_shared<arrow::Int64Scalar>(0);  // 索引为 0
    // std::shared_ptr<arrow::ChunkedArray> first_parts;
    // {
    //     arrow::Result<arrow::Datum> result =
    //         arrow::compute::CallFunction("list_element", {arrow::Datum(split_result), arrow::Datum(index_scalar)}, &ctx);
    //     ARROW_CHECK_OK(result.status());
    //     first_parts = result->chunked_array();
    // }
    // return first_parts;
}
// ========================
// 创建测试数据：生成一个包含随机 int32 的 ChunkedArray
// ========================
std::shared_ptr<arrow::ChunkedArray> create_num_data() {
    std::mt19937 gen(42);
    std::uniform_int_distribution<int32_t> value_dist(-1000, 1000);

    std::vector<std::shared_ptr<arrow::Array>> chunks;

    arrow::Int32Builder builder;

    for (int i = 0; i < 4096; ++i) {
        int32_t val = value_dist(gen);
        ARROW_CHECK_OK(builder.Append(val));
    }

    std::shared_ptr<arrow::Array> result;
    ARROW_CHECK_OK(builder.Finish(&result));
    return std::make_shared<arrow::ChunkedArray>(result);
}
std::shared_ptr<arrow::ChunkedArray> compute_num(
    const std::shared_ptr<arrow::ChunkedArray>& left,
    const std::shared_ptr<arrow::ChunkedArray>& right,
    CustomMemoryPool* mem_pool) {

    // 确保类型匹配
    ARROW_CHECK_EQ(left->type()->id(), arrow::Type::INT32);
    ARROW_CHECK_EQ(right->type()->id(), arrow::Type::INT32);

    // 确保长度一致
    ARROW_CHECK_EQ(left->length(), right->length());

    // 使用 Arrow Compute API 进行向量化加法
    arrow::compute::ExecContext exec_context(mem_pool);

    auto result = arrow::compute::CallFunction("add", {left, right}, &exec_context);
    ARROW_CHECK_OK(result.status());

    return result->chunked_array();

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
    std::mt19937 gen(42);
    std::uniform_int_distribution<> num_strings_dist(4090,4096);     // 1~10 个字符串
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
    const std::string cache_file = "./data/100k_4096_name.arrow";
    CustomMemoryPool* mem_pool=new CustomMemoryPool();
    std::vector<std::shared_ptr<arrow::ChunkedArray>> results;
    //results.reserve(100000);
    auto load_res=LoadMultipleChunkedArrays(cache_file);
    std::vector<std::shared_ptr<arrow::ChunkedArray>> projects=load_res.ValueOrDie();
    // std::vector<std::shared_ptr<arrow::ChunkedArray>> projects_1;
    // std::vector<std::shared_ptr<arrow::ChunkedArray>> projects_2;
    // for(int i=0;i<100*1000;i++){
    //     projects_1.push_back(create_num_data());
    //     projects_2.push_back(create_num_data());
    // }
    // auto status = SaveMultipleChunkedArrays(projects, cache_file);
    // if (!status.ok()) {
    //     std::cerr << "Failed to save: " << status.ToString() << std::endl;
    //     return 1;
    // }
    std::cout<<"start!"<<std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    for(int i=0;i<100*1000;i++){
        auto first_parts=compute(projects[i],mem_pool);
        //auto first_parts=compute_num(projects_1[i],projects_2[i],mem_pool);
        //std::cout << "Result: " << first_parts->ToString() << std::endl;
        //results.push_back(std::move(first_parts));
    }
    auto end_time = std::chrono::high_resolution_clock::now();

    // --- 计算耗时 ---
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    std::cout << "Total execution time: " << duration.count() << " ms" << std::endl;

    std::cout<<"total alloc:"<<mem_pool->alloc_cnt<<std::endl;

    std::cout<<"total free:"<<mem_pool->free_cnt<<std::endl;

    std::cout<<"total realloc:"<<mem_pool->re_cnt<<std::endl;

    return 0;
}