// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// 只读取安装库的配置选择结果；不创建仿真器、不修改时序、不运行工作负载。
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <fstream>
#include <map>
#include <string>
int main(int argc, char** argv)
{
    if (argc < 3 || argc > 5)
        return 2;
    setenv("soc_version", argv[2], 1);
    if (!dlopen("libz.so.1", RTLD_LAZY | RTLD_GLOBAL))
        return 7;
    std::string common = std::string(argv[1]);
    common = common.substr(0, common.find_last_of('/') + 1) + "libcommon.so";
    if (!dlopen(common.c_str(), RTLD_LAZY | RTLD_GLOBAL)) {
        std::cerr << dlerror() << '\n';
        return 6;
    }
    void* handle = dlopen(argv[1], RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        std::cerr << dlerror() << '\n';
        return 3;
    }
    using Map = std::map<std::string, std::string>;
    using Get = Map& (*)();
    auto get = reinterpret_cast<Get>(dlsym(handle, "_Z11get_cfg_mapv"));
    if (!get)
        return 4;
    const auto& config = get();
    if (argc >= 4) {
        using Read = std::string (*)(const std::string&);
        auto read =
            reinterpret_cast<Read>(dlsym(RTLD_DEFAULT, "_ZN19camodel_file_config22get_config_by_filenameERKSs"));
        if (!read)
            return 8;
        const auto text = read(std::string(argv[3]));
        if (argc == 5) {
            std::ofstream output(argv[4]);
            if (!output)
                return 9;
            output << text;
        } else
            std::cout << text;
        return 0;
    }
    const auto it = config.find("1982_cloud_config.toml");
    if (it == config.end())
        return 5;
    std::cout << it->second << '\n';
}
