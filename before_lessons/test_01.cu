#include <stdio.h>

int main() {
    printf("文件：%s\n", __FILE__);
    printf("行号：%d\n", __LINE__);
    printf("函数：%s\n", __FUNCTION__);
    printf("日期：%s\n", __DATE__);
    return 0;
}