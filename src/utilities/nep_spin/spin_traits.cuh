/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once
#ifndef __CUDACC_RTC__
#include <type_traits>
#include <utility>
namespace nep_spin
{
namespace spin_traits = std;
}
#else
namespace nep_spin
{
namespace spin_traits
{
template <class T, T Value>
struct integral_constant {
  static constexpr T value = Value;
};
using false_type = integral_constant<bool, false>;
using true_type = integral_constant<bool, true>;

template <class A, class B>
struct is_same : false_type {
};
template <class A>
struct is_same<A, A> : true_type {
};

template <class Base, class Derived>
struct is_base_of : integral_constant<bool, __is_base_of(Base, Derived)> {
};

template <bool Condition, class A, class B>
struct conditional {
  using type = A;
};
template <class A, class B>
struct conditional<false, A, B> {
  using type = B;
};

template <decltype(sizeof(0))... Indices>
struct index_sequence {
};
template <decltype(sizeof(0)) N, decltype(sizeof(0))... Indices>
struct make_index_sequence_impl : make_index_sequence_impl<N - 1, N - 1, Indices...> {
};
template <decltype(sizeof(0))... Indices>
struct make_index_sequence_impl<0, Indices...> {
  using type = index_sequence<Indices...>;
};
template <decltype(sizeof(0)) N>
using make_index_sequence = typename make_index_sequence_impl<N>::type;
} // namespace spin_traits
} // namespace nep_spin
#endif
