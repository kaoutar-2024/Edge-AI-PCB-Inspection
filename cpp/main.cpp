#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <array>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: pcb_inspect model.onnx classes.txt image.png\n";
        return 1;
    }
    try {
        std::ifstream labels_file(argv[2]);
        std::vector<std::string> labels;
        for (std::string line; std::getline(labels_file,line);) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (!line.empty()) labels.push_back(line);
        }
        if (labels.empty()) throw std::runtime_error("Missing labels");
        cv::Mat image=cv::imread(argv[3]);
        if (image.empty()) throw std::runtime_error("Cannot read image");
        cv::cvtColor(image,image,cv::COLOR_BGR2RGB);
        cv::resize(image,image,cv::Size(96,96));
        image.convertTo(image,CV_32FC3);
        if (!image.isContinuous()) image=image.clone();
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"pcb");
        Ort::SessionOptions options;
        Ort::Session session(env,argv[1],options);
        Ort::AllocatorWithDefaultOptions allocator;
        auto input=session.GetInputNameAllocated(0,allocator);
        auto output=session.GetOutputNameAllocated(0,allocator);
        const char* inputs[]={input.get()};
        const char* outputs[]={output.get()};
        std::array<int64_t,4> shape={1,96,96,3};
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto tensor=Ort::Value::CreateTensor<float>(memory,image.ptr<float>(),96*96*3,shape.data(),shape.size());
        auto start=std::chrono::steady_clock::now();
        auto result=session.Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
        auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(result[0].GetTensorTypeAndShapeInfo().GetElementCount()!=labels.size()) throw std::runtime_error("Label count mismatch");
        const float* scores=result[0].GetTensorData<float>();
        auto best=std::max_element(scores,scores+labels.size())-scores;
        for(size_t i=0;i<labels.size();++i) std::cout<<labels[i]<<": "<<scores[i]<<"\n";
        std::cout<<"Prediction: "<<labels[best]<<"\nInference ms: "<<elapsed<<"\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 2;
    }
}
