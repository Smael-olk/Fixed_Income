// daycount.hpp 

#pragma once
#include <cmath>

// use of inline so CPU doesn't emit a function call
// it just copies the code directly at each call site saving some time
// makes sense as these functions are not heavy (smaller than overhead of function calls)
enum class DayCount {Act360, Act365, Thirty360};

struct Date {int y; unsigned m; unsigned d;};

// Fliegel-Van Flandern algorithm
// Turns a date into serial date number / Julian day Number 

inline long long day_number(Date dt) {
    long long y = dt.y, m =dt.m;
    long long a = (14-m)/12;
    y = y + 4800 -a;
    m = m+ 12*a -3;
    return (long long) dt.d + (153*m+2)/5 + 365*y 
    + y/4 - y/100 + y/400 - 32045;
}

inline long long actual_days(Date from, Date to){
    return day_number(to) - day_number(from);
}

inline double year_fraction(DayCount dc, Date from, Date to){
    switch(dc){
        case DayCount::Act360 : return actual_days(from,to) / 360.0;
        case DayCount::Act365 : return actual_days(from,to) / 365.0;
        case DayCount::Thirty360 : {
            int y1 = from.y, m1 = (int)from.m, d1 = (int)from.d;
            int y2 = to.y, m2 = (int)to.m, d2 = (int)to.d;
            if(d1 == 31) d1=30;
            if(d2== 31 &&  d1==30) d2 = 30;
            long long days = 360LL * (y2-y1) + 30LL*(m2-m1) + (d2-d1);
            return days /360.0;
        }
    }
    return 0.0;
}

struct BondPrices { double clean, accrued, dirty; };

inline BondPrices clean_and_dirty(double dirty, double coupon, double since, double period){
    (void)period; // accrual = 100*coupon * since; period cancels
    double accrued = 100.0*coupon*since;
    return BondPrices{ dirty - accrued, accrued, dirty};
}